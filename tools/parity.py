"""Compare Heme's models with Hugging Face Transformers.

    python tools/parity.py make     # random models and PyTorch's results
    heme-checks parity
    python tools/parity.py verify   # Transformers loads what Heme saved
"""

import json
import pathlib
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file
from transformers import (AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel, LlamaConfig,
                          LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM)

out = pathlib.Path(__file__).resolve().parent.parent / "build" / "parity"
NAMES = ["gpt2", "llama", "qwen2"]
VOCAB, CONTEXT, NEW = 97, 24, 30


def build(name):
    llama = dict(vocab_size=VOCAB, max_position_embeddings=CONTEXT, hidden_size=48,
                 intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
                 rms_norm_eps=1e-6, attn_implementation="eager")
    if name == "gpt2":
        return GPT2LMHeadModel(GPT2Config(
            vocab_size=VOCAB, n_positions=CONTEXT, n_embd=48, n_head=4, n_layer=3,
            resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0))
    if name == "llama":
        return LlamaForCausalLM(LlamaConfig(num_key_value_heads=2, tie_word_embeddings=False, **llama))
    return Qwen2ForCausalLM(Qwen2Config(num_key_value_heads=4, tie_word_embeddings=True,
                                        use_sliding_window=False, **llama))


def greedy(model, ids, count):
    """Greedy decoding with a window that slides past the context length."""
    ids = list(ids)
    with torch.no_grad():
        for _ in range(count):
            window = torch.tensor([ids[-CONTEXT:]])
            ids.append(int(model(window, use_cache=False).logits[0, -1].argmax()))
    return ids


def make(name):
    torch.manual_seed(NAMES.index(name))
    model = build(name).eval()
    # Larger than the default init, so every op is exercised away from zero.
    with torch.no_grad():
        for _, p in model.named_parameters():
            if p.dim() > 1:
                p.normal_(0, 0.1)
    folder = out / name
    shutil.rmtree(folder, ignore_errors=True)
    # The LLaMA checkpoint is sharded, to cover the index file.
    model.save_pretrained(folder, max_shard_size="60KB" if name == "llama" else "5GB")

    tokens = torch.randint(0, VOCAB, (2, 16))
    targets = torch.randint(0, VOCAB, (2, 16))
    logits = model(tokens, use_cache=False).logits
    loss = torch.nn.functional.cross_entropy(logits.view(-1, VOCAB), targets.view(-1))
    loss.backward()
    reference = {
        "tokens": tokens.float(),
        "targets": targets.float(),
        "logits": logits.detach().reshape(32, VOCAB),
        "loss": loss.detach().reshape(1),
        # 5 prompt tokens plus NEW passes the context length of 24.
        "generated": torch.tensor(greedy(model, tokens.view(-1)[:5].tolist(), NEW)).float(),
    }
    prefix = "transformer." if name == "gpt2" else ""
    for key, p in model.named_parameters():
        reference["grad." + key.removeprefix(prefix)] = p.grad.clone()
    save_file({k: v.contiguous() for k, v in reference.items()}, folder / "reference.safetensors")


def verify(name):
    saved = out / name / "saved"
    model, info = AutoModelForCausalLM.from_pretrained(saved, output_loading_info=True,
                                                       attn_implementation="eager")
    missing = set(info["missing_keys"]) - {"lm_head.weight"}
    assert not missing and not info["unexpected_keys"], (name, info)
    reference = load_file(out / name / "reference.safetensors")
    with torch.no_grad():
        logits = model.eval()(reference["tokens"].long(), use_cache=False).logits.reshape(32, VOCAB)
    error = (logits - reference["logits"]).abs().max().item()
    assert error < 1e-4, (name, error)
    print(f"ok transformers loads Heme's {name} save, max error {error:.2e}")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "make"
    for name in NAMES:
        make(name) if step == "make" else verify(name)
    if step == "make":
        print("wrote", out)
