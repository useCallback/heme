"""Cross-check Heme's LoRA and fine-tuning against PEFT and PyTorch.

`python tools/lora_check.py make` writes tiny GPT-2 and LLaMA models with PEFT
adapters for `heme-checks lora`; `python tools/lora_check.py verify` compares
what it wrote back. Needs `peft` besides tools/requirements.txt.
"""

import pathlib
import sys

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import (AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel,
                          LlamaConfig, LlamaForCausalLM)

root = pathlib.Path(__file__).resolve().parent.parent / "build" / "lora"

# The same sequences as `checks/lora.blood`: (tokens, masked).
EXAMPLES = [([3, 9, 27, 4, 11, 33, 2, 8, 24], 0), ([5, 25, 1, 7, 49, 6], 3)]
STEPS = 5


def build(kind):
    torch.manual_seed(1)
    if kind == "gpt2":
        model = GPT2LMHeadModel(GPT2Config(vocab_size=64, n_positions=32, n_embd=32,
                                           n_head=4, n_layer=2, resid_pdrop=0.0,
                                           embd_pdrop=0.0, attn_pdrop=0.0))
        config = LoraConfig(r=4, lora_alpha=7, target_modules=["c_attn", "c_proj", "c_fc"],
                            fan_in_fan_out=True, task_type="CAUSAL_LM")
    else:
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=64, max_position_embeddings=32, hidden_size=32, intermediate_size=48,
            num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
            tie_word_embeddings=False))
        config = LoraConfig(r=3, lora_alpha=5, use_rslora=True, task_type="CAUSAL_LM",
                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                            "gate_proj", "up_proj", "down_proj"])
    return model.eval(), config


def make():
    for kind in ("gpt2", "llama"):
        at = root / kind
        model, config = build(kind)
        model.save_pretrained(at / "base")
        peft = get_peft_model(model, config)
        with torch.no_grad():
            for name, weight in peft.named_parameters():
                if "lora_" in name:
                    weight.normal_(0.0, 0.2)
        peft.save_pretrained(at / "peft")
        ids = torch.tensor([3, 9, 27, 4, 11, 33, 2, 8])
        save_file({"ids": ids.float()}, at / "input.safetensors")


def base_model(kind):
    return AutoModelForCausalLM.from_pretrained(root / kind / "base", dtype=torch.float32).eval()


def logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids[None], use_cache=False).logits[0]


def train(model):
    """The updates `heme.Trainer` makes: AdamW, gradient clipped to norm 1."""
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=0.01, weight_decay=0.01)
    length = max(len(tokens) for tokens, _ in EXAMPLES) - 1
    inputs = torch.zeros(len(EXAMPLES), length, dtype=torch.long)
    targets = torch.full((len(EXAMPLES), length), -100)
    for row, (tokens, masked) in enumerate(EXAMPLES):
        inputs[row, :len(tokens) - 1] = torch.tensor(tokens[:-1])
        kept = [-100 if t < masked else tokens[t] for t in range(1, len(tokens))]
        targets[row, :len(kept)] = torch.tensor(kept)
    for _ in range(STEPS):
        optimizer.zero_grad()
        out = model(input_ids=inputs, use_cache=False).logits
        torch.nn.functional.cross_entropy(out.flatten(0, 1), targets.flatten()).backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
    return model


failures = 0


def compare(label, got, want, tolerance):
    global failures
    worst = (got - want).abs().max().item()
    ok = got.shape == want.shape and worst <= tolerance
    failures += not ok
    print(f"{'ok' if ok else 'FAIL'} {label}: largest difference {worst:.2e}")


def verify():
    for kind in ("gpt2", "llama"):
        at = root / kind
        heme = load_file(at / "heme.safetensors")
        ids = load_file(at / "input.safetensors")["ids"].long()
        plain = logits(base_model(kind), ids)

        theirs = logits(PeftModel.from_pretrained(base_model(kind), at / "peft").eval(), ids)
        assert (theirs - plain).abs().max() > 0.1, "the adapter must matter"
        compare(f"{kind}: PEFT adapter in Heme", heme["applied"], theirs, 1e-4)
        merged = AutoModelForCausalLM.from_pretrained(at / "merged", dtype=torch.float32).eval()
        compare(f"{kind}: Heme's merged model", logits(merged, ids), theirs, 1e-4)

        ours = PeftModel.from_pretrained(base_model(kind), at / "trained").eval()
        assert (heme["trained"] - plain).abs().max() > 0.1, "training must matter"
        compare(f"{kind}: Heme adapter in PEFT", logits(ours, ids), heme["trained"], 1e-4)

        start = PeftModel.from_pretrained(base_model(kind), at / "start", is_trainable=True)
        compare(f"{kind}: LoRA training, PEFT against Heme",
                logits(train(start.eval()), ids), heme["trained"], 2e-3)

        full = AutoModelForCausalLM.from_pretrained(at / "full", dtype=torch.float32).eval()
        compare(f"{kind}: Heme's fine-tuned model", logits(full, ids), heme["full"], 1e-4)
        compare(f"{kind}: full training, PyTorch against Heme",
                logits(train(base_model(kind)), ids), heme["full"], 2e-3)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    {"make": make, "verify": verify}[sys.argv[1]]()
