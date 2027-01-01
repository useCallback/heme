"""The same workloads as `heme_checks.bench`, in PyTorch on CPU."""

import time

import torch
from transformers import GPT2Config, GPT2LMHeadModel

for n, reps in [(256, 20), (1024, 5), (2048, 2)]:
    a, b = torch.randn(n, n), torch.randn(n, n)
    a @ b
    start = time.perf_counter()
    for _ in range(reps):
        a @ b
    ms = (time.perf_counter() - start) * 1000 / reps
    print(f"matmul {n}: {ms:.2f} ms, {2 * n**3 / (ms * 1e6):.1f} GFLOP/s")

for vocab, batch in [(512, 8), (32000, 4)]:
    config = GPT2Config(bos_token_id=0, eos_token_id=0, vocab_size=vocab, n_positions=128, n_embd=256, n_head=8, n_layer=4,
                        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(config)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokens = torch.randint(0, vocab, (batch, 128))
    targets = torch.randint(0, vocab, (batch, 128))
    start = time.perf_counter()
    for _ in range(10):
        opt.zero_grad()
        logits = model(tokens, use_cache=False).logits
        torch.nn.functional.cross_entropy(logits.view(-1, vocab), targets.view(-1)).backward()
        opt.step()
    print(f"train step, vocab {vocab}: {(time.perf_counter() - start) * 100:.0f} ms ({torch.get_num_threads()} threads)")
