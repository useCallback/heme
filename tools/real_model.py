"""Download a public checkpoint and record Transformers' logits for it.

    python tools/real_model.py [repo] [dir]
    heme-checks logits <dir>
"""

import pathlib
import sys

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

repo = sys.argv[1] if len(sys.argv) > 1 else "HuggingFaceTB/SmolLM2-135M"
folder = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "build/real")
snapshot_download(repo, local_dir=folder, allow_patterns=["*.json", "*.safetensors"])

model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()
tokens = torch.tensor([[504, 3575, 282, 4649, 314]])
with torch.no_grad():
    logits = model(tokens, use_cache=False).logits[0]
    generated = model.generate(tokens, max_new_tokens=8, do_sample=False)[0]
save_file({"tokens": tokens.float().contiguous(), "logits": logits.contiguous(),
           "generated": generated.float().contiguous()}, folder / "reference.safetensors")
print("wrote", folder / "reference.safetensors")
