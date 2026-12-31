"""`make`: fetch real tokenizers and write inputs for `heme-checks tokenizers`.
`verify`: compare Heme's ids, decoded text and chat prompts with Hugging Face."""

import json
import pathlib
import random
import sys
import unicodedata
import urllib.request

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

build = pathlib.Path(__file__).resolve().parent.parent / "build"
hf = build / "hf"
out = build / "tok"

REPOS = {
    "smollm2": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "smollm2-base": "HuggingFaceTB/SmolLM2-135M",
    "qwen2": "Qwen/Qwen2-0.5B-Instruct",
    "llama3": "NousResearch/Meta-Llama-3-8B-Instruct",
    "bert": "google-bert/bert-base-uncased",
    "bert-cased": "google-bert/bert-base-cased",
    "t5": "google-t5/t5-small",
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
}

HANDWRITTEN = [
    "", " ", "   ", "\n", "\n\n\n", "x", " x", "x ", "Hello world", "Hello, world!", " leading", "trailing   ",
    "it's we'll they've I'd I'm you're can't IT'S WE'LL 'S 'ſ a'b ''s",
    "a  b   c\n\nd\t e \r\n f\r\r g \n h  \n  ", "price: $1,234.56!!! 3.14159 1234567890 ½ ² Ⅻ ١٢٣ 𝟘𝟙",
    "naïve café façade Ångström İstanbul ΟΔΟΣ ﬁnd ǅ", "e\u0301 a\u030a\u0327 \u212b \uf900 \u2126 ａｂｃ１２３",
    "中文分词很有趣。日本語のテキスト、한국어 텍스트", "emoji 🚀🔥 👨‍👩‍👧‍👦 🇳🇴 👍🏽 ❤️",
    "русский язык, مرحبا بالعالم, नमस्ते दुनिया, ภาษาไทย", "tab\there\u00a0nbsp\u2003em\u3000ideo\u200bzwsp\ufeffbom",
    "ctrl\x00\x01\x07\x1c\x7f\x85\ufffd end", "▁ already▁marked ▁▁", "<s> hi </s> <unk>",
    "<|endoftext|><|im_start|>user\nhi<|im_end|>\n", "<|begin_of_text|> a <|eot_id|>b", "[CLS] a [SEP] [MASK].[PAD]",
    "[INST] x [/INST]", "<extra_id_0> and <extra_id_99></s>", "  <s>  <mask>  ", "a" * 300, "ab " * 200,
    "supercalifragilisticexpialidocious" * 5, "don ' t stop . now ? yes ! ok , n't 'm 're",
]


def corpus():
    rng = random.Random(7)
    pools = [
        "etaoinshrdlu ETAOIN", "0123456789", " \t\n\r", ".,;:!?'\"()[]{}<>-_/\\@#$%^&*+=|~`",
        "àéîõüçñßæøåÀÉ", "中文字漢語あいうカキク", "🚀🔥😀✨👍", "αβγδΣΟабвгд", "\u0301\u0308\u0327\u093f\u094d",
        "'sStTrReEvVmMlLdD",
    ]
    samples = list(HANDWRITTEN)
    for _ in range(600):
        chosen = rng.sample(pools, rng.randint(1, 4))
        samples.append("".join(rng.choice(rng.choice(chosen)) for _ in range(rng.randint(1, 80))))
    # Every assigned character, between letters, spaces and itself.
    assigned = [chr(c) for c in range(0x110000)
                if unicodedata.category(chr(c)) not in ("Cn", "Cs", "Co")]
    for i in range(0, len(assigned), 24):
        samples.append("".join(f"a{c} {c}{c}B" if k % 3 == 0 else f" {c}1" if k % 3 == 1 else c
                               for k, c in enumerate(assigned[i:i + 24])))
    # Every decomposable character taken apart, then runs of marks out of order.
    taken = [unicodedata.normalize("NFD", c) for c in assigned if unicodedata.normalize("NFD", c) != c]
    samples += [" ".join(taken[i:i + 40]) for i in range(0, len(taken), 40)]
    marks = [c for c in assigned if unicodedata.combining(c)]
    for _ in range(400):
        samples.append("".join(rng.choice("aeoq \u1100\u1161\u11a8") + "".join(rng.sample(marks, rng.randint(1, 5)))
                               for _ in range(8)))
    samples.append("".join(map(chr, [0x105D2, 0x307, 0x11382, 0x113C9, 0x1611E, 0x1611E, 0x1611E, 0x1611F,
                                     0x16D67, 0x16D67, 0x16D63, 0x16D68])))
    return samples


CHATML = ("{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + "
          "'<|im_end|>' + '\\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}")
MISTRAL = ("{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
           "{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}"
           "{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}"
           "{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token}}{% else %}"
           "{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}")

CHATS = [
    [["user", "Hi"]],
    [["system", "Be brief."], ["user", "  What is 2+2?  "], ["assistant", "\n 4 \n"], ["user", "Thanks"]],
    [["user", "a"], ["assistant", "b"]],
    [["system", "only a system message"]],
    [["assistant", "I start"]],
    [["user", "a"], ["user", "b"]],
    [["tool", "x"]],
    [["user", "\u00a0\u3000 quotes \" and {{ braces }} <|im_end|> \x1c"], ["assistant", " \x1f ok \u2028"]],
]


def templates():
    found = [{"chat_template": CHATML, "bos_token": "<s>", "eos_token": "</s>"},
             {"chat_template": MISTRAL, "bos_token": "<s>", "eos_token": {"content": "</s>"}}]
    for name in ("smollm2", "qwen2", "llama3", "mistral"):
        found.append(json.loads((hf / name / "tokenizer_config.json").read_text(encoding="utf-8")))
    return found


def write(name, value):
    (out / name).write_text(json.dumps(value), encoding="utf-8")


def make():
    out.mkdir(parents=True, exist_ok=True)
    for name, repo in REPOS.items():
        (hf / name).mkdir(parents=True, exist_ok=True)
        for file in ("tokenizer.json", "tokenizer_config.json"):
            target = hf / name / file
            if not target.exists():
                print("downloading", repo, file)
                urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{file}", target)
    write("names.json", list(REPOS))
    write("samples.json", corpus())
    write("templates.json", templates())
    write("chats.json", CHATS)
    print("wrote", out)


def verify():
    samples = json.loads((out / "samples.json").read_text(encoding="utf-8"))
    failed = 0
    for name in REPOS:
        reference = Tokenizer.from_file(str(hf / name / "tokenizer.json"))
        rows = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))["rows"]
        assert len(rows) == len(samples)
        wrong = {"encode": [], "encode_raw": [], "decode": [], "decode_text": []}
        for text, (ids, raw, decoded, plain) in zip(samples, rows):
            want = reference.encode(text).ids
            checks = {
                "encode": (ids, want),
                "encode_raw": (raw, reference.encode(text, add_special_tokens=False).ids),
                "decode": (decoded, reference.decode(want, skip_special_tokens=False)),
                "decode_text": (plain, reference.decode(want, skip_special_tokens=True)),
            }
            for kind, (got, expected) in checks.items():
                if got != expected:
                    wrong[kind].append((text, got, expected))
        bad = {kind: len(v) for kind, v in wrong.items() if v}
        print(f"{'FAIL' if bad else 'ok'} {name}: {len(samples)} texts {bad or 'identical'}")
        for kind, cases in wrong.items():
            for text, got, expected in cases[:3]:
                at = next((i for i, (a, b) in enumerate(zip(got, expected)) if a != b),
                          min(len(got), len(expected)))
                print(f"   {kind} {text[:60]!r}\n      heme {got[max(at - 3, 0):at + 8]!r}\n"
                      f"      hf   {expected[max(at - 3, 0):at + 8]!r}")
        failed += bool(bad)

    rendered = json.loads((out / "rendered.json").read_text(encoding="utf-8"))
    base = str(hf / "smollm2" / "tokenizer.json")
    for number, (config, got) in enumerate(zip(templates(), rendered)):
        text = lambda t: t["content"] if isinstance(t, dict) else t
        renderer = PreTrainedTokenizerFast(tokenizer_file=base, bos_token=text(config.get("bos_token")),
                                           eos_token=text(config.get("eos_token")))
        mismatches = 0
        cases = [(chat, prompt) for chat in CHATS for prompt in (False, True)]
        for (chat, prompt), mine in zip(cases, got):
            messages = [{"role": r, "content": c} for r, c in chat]
            try:
                want = renderer.apply_chat_template(messages, chat_template=config["chat_template"],
                                                    tokenize=False, add_generation_prompt=prompt)
            except Exception:
                want = None
            if mine != want:
                mismatches += 1
                if mismatches <= 3:
                    print(f"   {chat!r} prompt={prompt}\n      heme {mine!r}\n      hf   {want!r}")
        print(f"{'FAIL' if mismatches else 'ok'} chat template {number}: {len(cases)} conversations")
        failed += bool(mismatches)
    sys.exit(1 if failed else 0)


make() if sys.argv[1] == "make" else verify()
