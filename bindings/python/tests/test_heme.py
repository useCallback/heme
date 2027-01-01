"""Run against a built library and a tiny model:

    heme train README.md build/tiny 20
    python bindings/python/tests/test_heme.py build/tiny
"""

import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import heme  # noqa: E402

MODEL = os.environ.get("HEME_MODEL", "")


def write_safetensors(path, tensors):
    """{name: shape}, filled with small deterministic values."""
    header, blobs, at = {}, [], 0
    for k, (name, shape) in enumerate(tensors.items()):
        n = 1
        for d in shape:
            n *= d
        blob = struct.pack(f"<{n}f", *[((i * 31 + k * 7) % 97 - 48) / 960 for i in range(n)])
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [at, at + len(blob)]}
        blobs.append(blob)
        at += len(blob)
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head + b"".join(blobs))


def tiny_bert(folder, tokenizer_json):
    with open(tokenizer_json, encoding="utf-8") as f:
        vocab = len(json.load(f)["model"]["vocab"])
    w, hidden, positions = 8, 16, 64
    config = {"model_type": "bert", "vocab_size": vocab, "max_position_embeddings": positions,
              "hidden_size": w, "num_attention_heads": 2, "intermediate_size": hidden,
              "num_hidden_layers": 1, "type_vocab_size": 2}
    t = {"embeddings.word_embeddings.weight": [vocab, w], "embeddings.position_embeddings.weight": [positions, w],
         "embeddings.token_type_embeddings.weight": [2, w], "embeddings.LayerNorm.weight": [w],
         "embeddings.LayerNorm.bias": [w]}
    p = "encoder.layer.0."
    for part, shape in [("attention.self.query", [w, w]), ("attention.self.key", [w, w]),
                        ("attention.self.value", [w, w]), ("attention.output.dense", [w, w]),
                        ("intermediate.dense", [hidden, w]), ("output.dense", [w, hidden])]:
        t[p + part + ".weight"] = shape
        t[p + part + ".bias"] = shape[:1]
    for part in ("attention.output.LayerNorm", "output.LayerNorm"):
        t[p + part + ".weight"] = [w]
        t[p + part + ".bias"] = [w]
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump(config, f)
    write_safetensors(os.path.join(folder, "model.safetensors"), t)
    shutil.copy(tokenizer_json, os.path.join(folder, "tokenizer.json"))


class HemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = heme.Model(MODEL)
        cls.tmp = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        cls.model.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_tokenizer(self):
        ids = self.model.encode("Heme is a library")
        self.assertTrue(ids)
        self.assertEqual(self.model.decode(ids), "Heme is a library")
        with heme.Tokenizer(os.path.join(MODEL, "tokenizer.json")) as t:
            self.assertEqual(t.encode("Heme is a library"), ids)
            self.assertEqual(t.decode(ids), "Heme is a library")
            self.assertEqual(t.encode(""), [])
            self.assertEqual(t.decode([]), "")
            unicode = "naïve café — 日本語"
            self.assertEqual(t.decode(t.encode(unicode)), unicode)

    def test_info_and_logits(self):
        info = self.model.info
        self.assertEqual(info["context"], 64)
        ids = self.model.encode("the model")
        last = self.model.logits(ids)
        every = self.model.logits(ids, all_positions=True)
        self.assertEqual(len(last), info["vocab"])
        self.assertEqual(len(every), info["vocab"] * len(ids))
        for a, b in zip(last, every[-info["vocab"]:]):
            self.assertAlmostEqual(a, b, places=4)

    def test_generation(self):
        greedy = self.model.generate("The ", 8)
        self.assertEqual(greedy, self.model.generate("The ", 8))
        sampled = self.model.generate("The ", 8, temperature=0.9, top_k=20, top_p=0.9, seed=3)
        self.assertEqual(sampled, self.model.generate("The ", 8, temperature=0.9, top_k=20, top_p=0.9, seed=3))
        ids = self.model.encode("The ")
        with self.model.session(ids) as s:
            streamed = s.generate(4) + s.generate(4)
        self.assertEqual(self.model.decode(streamed), greedy)
        with self.model.session(ids) as s:
            self.assertEqual(s.generate(8, speculate=True), streamed)
        with self.model.session(ids) as s:
            # Stops at the context length, then has nothing to add.
            self.assertEqual(len(s.generate(10**9)) + len(ids), 65)
            self.assertEqual(s.generate(5), [])

    def test_int8(self):
        with heme.Model(MODEL, int8=True) as m:
            self.assertTrue(m.generate("The ", 4))

    def test_errors(self):
        for bad in [lambda: heme.Model("no/such/dir"), lambda: heme.Model(""),
                    lambda: heme.Tokenizer(os.path.join(MODEL, "config.json")),
                    lambda: heme.Embedder(MODEL), lambda: heme.Tensors(os.path.join(MODEL, "config.json")),
                    lambda: self.model.logits([]), lambda: self.model.logits([10**9]),
                    lambda: self.model.logits([1] * 65), lambda: self.model.session([]),
                    lambda: self.model.generate("", 3), lambda: self.model.generate("a", 3, temperature=-1),
                    lambda: self.model.generate("a", -1),
                    lambda: self.model.generate("a", 3, top_p=float("nan")),
                    lambda: self.model.chat_prompt([{"role": "user", "content": "hi"}])]:
            with self.assertRaises(heme.HemeError):
                bad()
        # The model is still usable after refused calls.
        self.assertTrue(self.model.generate("The ", 2))
        closed = heme.Model(MODEL)
        closed.close()
        closed.close()
        with self.assertRaises(heme.HemeError):
            closed.encode("x")

    def test_handles(self):
        lib = heme._library()
        err = heme.C.create_string_buffer(200)
        # Unknown, and of the wrong type.
        for handle in (0, 12345, self.model.handle):
            self.assertEqual(lib.heme_tensors_name(handle, 0, err, len(err)), 0)
        self.assertEqual(lib.heme_model_free(12345), 0)
        # Invalid UTF-8, no error buffer, a buffer of one byte.
        self.assertEqual(lib.heme_model_load(b"\xff", 1, 0, err, len(err)), 0)
        self.assertIn(b"UTF-8", err.value)
        self.assertEqual(lib.heme_model_load(b"x", 1, 0, None, 0), 0)
        one = heme.C.create_string_buffer(1)
        self.assertEqual(lib.heme_model_load(b"x", 1, 0, one, 1), 0)
        # A NULL pointer with a length traps inside the library; it still returns 0.
        self.assertEqual(lib.heme_model_load(None, 5, 0, err, len(err)), 0)
        self.assertNotEqual(lib.blood_last_trap_code(), 0)
        self.assertTrue(self.model.encode("still fine"))

    def test_chat(self):
        folder = os.path.join(self.tmp, "chat")
        shutil.copytree(MODEL, folder)
        # The Jinja source holds backslash-n, not newlines: Heme matches it exactly.
        chatml = (r"{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] "
                  r"+ '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}"
                  r"{{ '<|im_start|>assistant\n' }}{% endif %}")
        with open(os.path.join(folder, "tokenizer_config.json"), "w") as f:
            json.dump({"chat_template": chatml}, f)
        with heme.Model(folder) as m:
            self.assertEqual(m.chat_prompt([{"role": "user", "content": "hi"}]),
                             "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")
            with self.assertRaises(heme.HemeError):
                m.chat_prompt([{"role": "user"}])

    def test_embeddings(self):
        folder = os.path.join(self.tmp, "bert")
        os.makedirs(folder)
        tiny_bert(folder, os.path.join(MODEL, "tokenizer.json"))
        with heme.Embedder(folder) as e:
            mean = e.embed("hello world")
            self.assertEqual(len(mean), 8)
            self.assertEqual(mean, e.embed("hello world"))
            self.assertNotEqual(mean, e.embed("hello world", pooling="first"))
            with self.assertRaises(heme.HemeError):
                e.embed("hello", pooling="pooler")
            with self.assertRaises(heme.HemeError):
                e.embed("word " * 200)

    def test_tensors(self):
        with heme.Tensors(MODEL) as weights:
            self.assertIn("transformer.wte.weight", weights.names())
        path = os.path.join(self.tmp, "t.safetensors")
        with heme.Tensors() as t:
            t.add("a", [2, 3], range(6))
            t.add("empty", [0], [])
            with self.assertRaises(heme.HemeError):
                t.add("a", [1], [0])
            with self.assertRaises(heme.HemeError):
                t.add("b", [2], [0])
            with self.assertRaises(heme.HemeError):
                t.add("c", [2**40, 2**40], [0])
            t.save(path)
        with heme.Tensors(path) as back:
            self.assertEqual(back.names(), ["a", "empty"])
            shape, data = back["a"]
            self.assertEqual((shape, list(data)), ([2, 3], [0, 1, 2, 3, 4, 5]))
            self.assertEqual(list(back["empty"][1]), [])

    def test_finetune(self):
        data = os.path.join(self.tmp, "data.txt")
        with open(data, "w") as f:
            f.write("the quick brown fox jumps over the lazy dog. " * 40)
        full = os.path.join(self.tmp, "full")
        loss = heme.finetune(MODEL, data, full, steps=3, batch_size=2, learning_rate=1e-3)
        self.assertGreater(loss, 0)
        with heme.Model(full) as m:
            self.assertTrue(m.generate("the ", 3))
        adapter = os.path.join(self.tmp, "lora")
        heme.finetune(MODEL, data, adapter, steps=2, batch_size=2, learning_rate=1e-3, lora_rank=2)
        self.assertTrue(os.path.exists(os.path.join(adapter, "adapter_config.json")))
        for bad in (dict(out=full), dict(out=MODEL), dict(out=os.path.join(self.tmp, "x"), steps=0)):
            with self.assertRaises(heme.HemeError):
                heme.finetune(MODEL, data, bad["out"], steps=bad.get("steps", 1))

    def test_threads(self):
        expected = self.model.generate("The ", 4)
        results = []

        def work():
            with heme.Model(MODEL) as m:
                results.append(m.generate("The ", 4))

        threads = [threading.Thread(target=work) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(results, [expected] * 3)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        MODEL = sys.argv.pop(1)
    if not MODEL:
        sys.exit("give the model directory, or set HEME_MODEL")
    unittest.main()
