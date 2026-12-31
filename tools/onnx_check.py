"""`make`: export PyTorch models for Heme to run. `verify`: run Heme's export."""

import pathlib
import sys

import numpy as np
import onnx
import onnxruntime
import torch
from safetensors.numpy import load_file, save_file
from transformers import GPT2LMHeadModel

base = pathlib.Path(__file__).resolve().parent.parent / "build"
root = base / "onnx"
root.mkdir(parents=True, exist_ok=True)


class Cnn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
        self.norm = torch.nn.BatchNorm2d(8)
        self.depthwise = torch.nn.Conv2d(8, 8, 3, stride=2, groups=8)
        self.head = torch.nn.Linear(8 * 3 * 3, 10)

    def forward(self, x):
        x = torch.relu(self.norm(self.conv1(x)))
        x = torch.nn.functional.max_pool2d(x, 2)
        x = self.depthwise(x)
        x = torch.nn.functional.avg_pool2d(x, 2, stride=1, padding=1)[:, :, :3, :3]
        return torch.softmax(self.head(x.flatten(1)), dim=1)


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids, use_cache=False).logits


def export(model, example, path, name, dynamo):
    """`dynamo` picks PyTorch's current exporter, otherwise the TorchScript one."""
    torch.onnx.export(model, (example,), path, input_names=[name], output_names=["output"],
                      opset_version=None if dynamo else 17, dynamo=dynamo, external_data=False)


if sys.argv[1] == "make":
    torch.manual_seed(1)
    cnn = Cnn().eval()
    image = torch.randn(2, 3, 16, 16)
    export(cnn, image, root / "cnn.onnx", "image", False)
    export(cnn, image, root / "cnn_dynamo.onnx", "image", True)
    gpt = Logits(GPT2LMHeadModel.from_pretrained(base / "parity" / "gpt2", attn_implementation="eager")).eval()
    ids = torch.from_numpy(load_file(base / "parity" / "gpt2" / "reference.safetensors")["tokens"]).long()
    export(gpt, ids, root / "gpt2.onnx", "input_ids", True)
    with torch.no_grad():
        save_file({
            "image": image.numpy(),
            "cnn": cnn(image).numpy(),
            "input_ids": ids.float().numpy(),
            "gpt2": gpt(ids).numpy(),
        }, root / "expected.safetensors")
    print("wrote", root)
else:
    path = str(root / "heme_gpt.onnx")
    onnx.checker.check_model(path, full_check=True)
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    reference = load_file(base / "parity" / "gpt2" / "reference.safetensors")
    out = session.run(None, {"input_ids": reference["tokens"].astype(np.int64)})[0]
    error = np.abs(out - reference["logits"]).max()
    assert error < 1e-4, error
    print(f"ok onnx.checker and onnxruntime accept Heme's export, max error against PyTorch {error:.2e}")
