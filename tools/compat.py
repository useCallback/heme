"""Cross-check Heme's file formats against the reference libraries.

`python tools/compat.py make` writes files for `heme compat` to read;
`python tools/compat.py verify` loads the files `heme compat` wrote back.
"""

import pathlib
import sys

import gguf
import numpy as np
import torch
from safetensors.numpy import load_file, save_file

root = pathlib.Path(__file__).resolve().parent.parent / "build" / "compat"
root.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(0)
tensors = {
    "a.weight": rng.standard_normal((3, 4)).astype(np.float32),
    "b.bias": rng.standard_normal(5).astype(np.float32),
    "deep.conv": rng.standard_normal((2, 3, 4, 5)).astype(np.float32),
}
blocks = rng.standard_normal((4, 64)).astype(np.float32)


def check(name, got, want, tolerance=0.0):
    assert set(got) == set(want), f"{name}: names {sorted(got)} != {sorted(want)}"
    for key in want:
        g, w = np.asarray(got[key], np.float32), want[key]
        assert g.shape == w.shape, f"{name}: {key} shape {g.shape} != {w.shape}"
        assert np.abs(g - w).max() <= tolerance, f"{name}: {key} differs"
    print("ok", name)


if sys.argv[1] == "make":
    save_file(tensors, root / "in.safetensors")
    np.savez(root / "stored.npz", **tensors)
    np.savez_compressed(root / "deflated.npz", **tensors)
    np.save(root / "fortran.npy", np.asfortranarray(tensors["a.weight"]))
    state = {k: torch.from_numpy(v) for k, v in tensors.items()}
    # A transposed view (non-contiguous strides) and half precision.
    state["view"] = torch.from_numpy(tensors["a.weight"]).t()
    state["half"] = torch.from_numpy(tensors["b.bias"]).half()
    torch.save({"model": state, "epoch": 3}, root / "in.pt")
    reference = dict(tensors)
    reference.update({"model." + k: v.numpy().astype(np.float32).copy() for k, v in state.items()})

    writer = gguf.GGUFWriter(root / "in.gguf", "test")
    writer.add_tensor("plain", tensors["a.weight"])
    writer.add_tensor("half", tensors["a.weight"].astype(np.float16))
    reference["gguf.plain"] = tensors["a.weight"]
    reference["gguf.half"] = tensors["a.weight"].astype(np.float16).astype(np.float32)
    for kind in ["Q8_0", "Q4_0", "Q4_1"]:
        kind_id = getattr(gguf.GGMLQuantizationType, kind)
        packed = gguf.quants.quantize(blocks, kind_id)
        writer.add_tensor(kind, packed, raw_dtype=kind_id)
        reference["gguf." + kind] = gguf.quants.dequantize(packed, kind_id).astype(np.float32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    save_file({k: np.ascontiguousarray(v) for k, v in reference.items()}, root / "reference.safetensors")
    print("wrote", root)
else:
    check("safetensors written by Heme", load_file(root / "out.safetensors"), tensors)
    with np.load(root / "out.npz") as data:
        check("npz written by Heme", dict(data), tensors)
    loaded = torch.load(root / "out.pt", weights_only=True)
    check("torch.load of a Heme file", {k: v.numpy() for k, v in loaded.items()}, tensors)
    reader = gguf.GGUFReader(root / "out.gguf")
    got = {t.name: np.array(t.data).reshape(t.shape[::-1]) for t in reader.tensors}
    check("gguf written by Heme", got, tensors)
