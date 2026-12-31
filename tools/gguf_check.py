"""Compare Heme's GGUF reading with the `gguf` package and Transformers.

    python tools/gguf_check.py make               # random blocks of every type
    heme-checks gguf
    python tools/gguf_check.py verify

    heme-checks gguf <model.gguf>                 # a llama.cpp LLaMA or Qwen2
    python tools/gguf_check.py verify <model.gguf>
"""

import pathlib
import sys

import numpy as np

root = pathlib.Path(__file__).resolve().parent.parent / "build" / "gguf"

# name: (elements, bytes) per block, offsets of the half-precision numbers
BLOCKS = {
    "Q4_0": (32, 18, [0]), "Q4_1": (32, 20, [0, 2]), "Q5_0": (32, 22, [0]),
    "Q5_1": (32, 24, [0, 2]), "Q8_0": (32, 34, [0]), "Q2_K": (256, 84, [80, 82]),
    "Q3_K": (256, 110, [108]), "Q4_K": (256, 144, [0, 2]), "Q5_K": (256, 176, [0, 2]),
    "Q6_K": (256, 210, [208]),
}


def make():
    import gguf

    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    writer = gguf.GGUFWriter(root / "blocks.gguf", "test")
    for name, (_, size, halves) in BLOCKS.items():
        blocks = rng.integers(0, 256, (6, size), dtype=np.uint8)
        # Random bytes everywhere except the scales, which must stay finite.
        for at in halves:
            scales = rng.uniform(-0.1, 0.1, 6).astype(np.float16)
            blocks[:, at:at + 2] = scales.view(np.uint8).reshape(6, 2)
        writer.add_tensor(name, blocks.reshape(2, 3 * size),
                          raw_dtype=gguf.GGMLQuantizationType[name])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print("wrote", root / "blocks.gguf")


def verify_blocks():
    import gguf
    from safetensors.numpy import load_file

    got = load_file(root / "blocks.safetensors")
    for tensor in gguf.GGUFReader(root / "blocks.gguf").tensors:
        want = gguf.dequantize(tensor.data, tensor.tensor_type)
        have = got[tensor.name]
        assert have.shape == want.shape, f"{tensor.name}: {have.shape} != {want.shape}"
        np.testing.assert_allclose(have, want, rtol=1e-6, atol=1e-6, err_msg=tensor.name)
        print(f"ok gguf {tensor.name}: {want.size} values")


def verify_model(path):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    got = load_file(f"{path}.logits.safetensors")
    # Transformers has its own reader: names, layouts and config are independent.
    model = AutoModelForCausalLM.from_pretrained(
        str(path.parent), gguf_file=path.name, dtype=torch.float32).eval()
    with torch.no_grad():
        want = model(got["tokens"].long()[None], use_cache=False).logits[0]
    difference = (got["logits"] - want).abs().max().item()
    same = (got["logits"].argmax(-1) == want.argmax(-1)).all().item()
    print(f"{path.name}: max logit difference {difference:.2e}, "
          f"range {want.abs().max().item():.1f}, argmax agrees: {same}")
    assert same and difference < 1e-2
    print("ok gguf model", path.name)


if sys.argv[1] == "make":
    make()
elif len(sys.argv) > 2:
    verify_model(pathlib.Path(sys.argv[2]).resolve())
else:
    verify_blocks()
