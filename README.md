# Heme

[![CI](https://github.com/useCallback/heme/actions/workflows/ci.yml/badge.svg)](https://github.com/useCallback/heme/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A machine learning library written in [Blood](https://github.com/anomalyco/blood):
tensors and autograd, language models and training, model file formats, ONNX,
tokenizers, a DataFrame and linear algebra. No Python needed at run time.

> **Status: early (0.1.0).** Heme is checked against PyTorch, Transformers,
> NumPy and pandas, but it covers a small part of them and is slower than PyTorch
> on the CPU. See [what is not there](docs/roadmap.md) before relying on it.

## Install

You need [Blood 0.0.28](https://github.com/anomalyco/blood) and Clang
([details](docs/getting-started.md)).

```sh
git clone https://github.com/useCallback/heme
cd heme
./scripts/install.sh          # Windows PowerShell: .\scripts\install.ps1
heme help
```

To use the library in your own Blood package:

```sh
blood pkg add github:useCallback/heme@v0.1.0 --path heme --caps Scheduler,Fs
```

Blood gives a fetched package no host access unless you grant it: `Scheduler` is
for threads, `Fs` for loading and saving files. Leave one out if you do not use
that part.

## Use

Train a small model on any text file, then continue a prompt:

```sh
heme train notes.txt my-model 500     # run it again to train further
heme generate my-model "Once upon" 100
```

`generate` also runs GPT-2, LLaMA, Mistral and Qwen2 model directories from
Hugging Face. Byte-level BPE, WordPiece, Unigram and Metaspace tokenizers are
read ([which ones are verified](docs/formats.md)).

```sh
heme serve path/to/model 8080 --int8          # OpenAI-compatible API
heme finetune path/to/model data.txt out --lora 8
```

```sh
heme info model.safetensors
heme convert pytorch_model.bin model.safetensors
heme export my-model model.onnx
```

From Blood ([full example](examples/autograd.blood)):

```blood
let g = heme.Graph.new()
let vars = params.bind(mut g)
let inputs = g.input(x.dup())
let targets = g.input(y.dup())
let scaled = g.matmul(inputs, vars[w])
let predicted = g.add(scaled, vars[b])
let difference = g.sub(predicted, targets)
let squared = g.mul(difference, difference)
let loss = g.mean(squared)
g.backward(loss)
optimizer.step(mut params, g.grads_of(vars.view_of()).view_of())
```

## What is there

| Area | Contents |
|---|---|
| Tensors | f32; broadcasting, reductions, matmul (AVX2/FMA, threaded), conv and pooling |
| Autograd | arithmetic, activations, matmul, shape ops, softmax, layer, batch and RMS norm, convolution, pooling, dropout, losses |
| Layers | MLP, convolution, batch norm, RNN / GRU / LSTM, transformer encoder |
| Models | BERT, ViT, a small CNN; GPT-2 and LLaMA / Mistral / Qwen2 |
| Training | AdamW, Muon, SGD, RMSprop, Adagrad; schedules, checkpoints, fine-tuning, LoRA (PEFT format), data loader |
| Files | safetensors (sharded too), npy/npz, PyTorch `.pt`, GGUF (with llama.cpp K-quantized LLaMA and Qwen2 models), ONNX |
| Tokenizer | byte-level BPE (also training), WordPiece, Unigram, Metaspace; common chat templates |
| Generation | KV cache, int8 weights, continuous batching, prefix reuse, top-k / top-p / min-p, completion and chat server |
| Reinforcement learning | REINFORCE, DQN, PPO; cart-pole and grid world |
| Data | CSV DataFrame: filter, sort, group-by, merge, pivot, concat, missing values, datetimes, resample, rolling windows |
| Maths | solve, inverse, Cholesky, SVD, QR, eigenvalues, pseudo-inverse, least squares, statistics, FFT |
| GPU | matrix multiply only: OpenCL (tested) and CUDA (**never run**), Windows |

Model files are treated as untrusted input: `.pt` pickles are never executed, and
corrupt files are reported as errors.

## Verified against

| Check | Compares |
|---|---|
| parity | GPT-2, LLaMA, Qwen2 logits, loss, every gradient, cached generation with Transformers |
| layers | every layer above, BERT and ViT: outputs and gradients with PyTorch and Transformers |
| real model | SmolLM2-135M logits and greedy generation with Transformers |
| compat | weight files read and written both ways by the official libraries |
| onnx | PyTorch exports run by Heme; Heme's export run by ONNX Runtime |
| data | tokenizer, DataFrame and maths with `tokenizers`, pandas, NumPy |

How to run them: [docs/testing.md](docs/testing.md).

## Speed

Heme's large matrix multiplies and training steps are close to PyTorch's, and
PyTorch is usually still somewhat ahead. On an AMD Ryzen 5 PRO 5650U, Windows,
CPU only (training: five alternating runs, which vary widely on this laptop):

| Workload | Heme | PyTorch |
|---|---|---|
| matmul 256 | 39-45 GFLOP/s | 55-101 GFLOP/s |
| matmul 1024 | 112-138 GFLOP/s | 135-151 GFLOP/s |
| matmul 2048 | 128-137 GFLOP/s | 150-153 GFLOP/s |
| training step, 3.3M parameters, batch 8x128 | 369-544 ms | 362-494 ms |

Generation on the same machine, SmolLM2-135M:

| Task | Heme f32 | Heme int8 | Transformers f32 |
|---|---|---|---|
| 100 tokens, one prompt | 3.8 s | 1.9 s | 8.9 s |
| 8 prompts x 50 tokens, batched | 4.3 s | 3.1 s | 8.9 s |

Heme has not been compared with llama.cpp or vLLM.

[Why, and what would help](docs/roadmap.md#speed).

## Documentation

- [Getting started](docs/getting-started.md)
- [Command line](docs/cli.md)
- [Library guide](docs/library.md)
- [Model and file formats](docs/formats.md)
- [Architecture](docs/architecture.md)
- [Testing](docs/testing.md)
- [Roadmap and limitations](docs/roadmap.md)
- [Contributing](CONTRIBUTING.md)

## For coding agents

[`AGENTS.md`](AGENTS.md) covers working in this repository. Two skills ship in
[`skills/`](skills): `heme` (using the library) and `heme-dev` (changing it).
Copy them where your agent looks, for example `cp -r skills/* .claude/skills/`.
[`llms.txt`](llms.txt) indexes the docs.

## License

[MIT](LICENSE)
