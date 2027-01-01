<div align="center">

<img src="assets/banner.svg" alt="Heme: machine learning, written in Blood" width="100%">

<br>

[![CI](https://github.com/useCallback/heme/actions/workflows/ci.yml/badge.svg)](https://github.com/useCallback/heme/actions/workflows/ci.yml)
[![Bindings](https://github.com/useCallback/heme/actions/workflows/bindings.yml/badge.svg)](https://github.com/useCallback/heme/actions/workflows/bindings.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-b3122f.svg)](LICENSE)
[![Blood](https://img.shields.io/badge/Blood-0.0.28-8a0f25.svg)](https://github.com/anomalyco/blood)
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20Windows-555.svg)](docs/getting-started.md)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-2ea44f.svg)](CONTRIBUTING.md)

**[Website](https://usecallback.github.io/heme/)** · **[Quick start](#-quick-start)** · **[Features](#-everything-in-one-library)** · **[Speed](#-speed)** · **[Docs](docs/README.md)** · **[Roadmap](docs/roadmap.md)** · **[Contribute](CONTRIBUTING.md)**

</div>

---

Heme is a complete machine learning stack in one language: tensors and autograd,
neural network layers, LLM training and fine-tuning, fast inference with an
OpenAI-compatible server, every major model file format, real tokenizers,
DataFrames and linear algebra. It compiles to a **single native binary**. No
Python, no C++ extension layer, no dependency tree.

<table>
<tr>
<td width="33%" valign="top">

### 🏗️ Build anything
MLPs, CNNs, RNN / GRU / LSTM, transformers, BERT, ViT, GPT-2, LLaMA, Mistral,
Qwen2, or your own architecture from ops up.

</td>
<td width="33%" valign="top">

### ⚡ Train and serve
Full-weight and LoRA fine-tuning, reinforcement learning, KV cache, int8,
continuous batching, speculative decoding.

</td>
<td width="33%" valign="top">

### 🔬 Proven correct
Outputs **and gradients** are compared with PyTorch and Transformers, files with
the official libraries, data with NumPy and pandas.

</td>
</tr>
</table>

## 🚀 Quick start

**Download** a ready-made `heme` binary for Linux or Windows (x86-64 with AVX2)
from the [latest release](https://github.com/useCallback/heme/releases/latest).
Python, Node.js, C# and R packages are there too
([how to install them](docs/bindings.md)). Or build it yourself:

```sh
git clone https://github.com/useCallback/heme && cd heme
./scripts/install.sh          # Windows PowerShell: .\scripts\install.ps1
```

<sub>Needs [Blood 0.0.28](https://github.com/anomalyco/blood) and Clang on x86-64 with AVX2.
[Details](docs/getting-started.md).</sub>

From a text file to your own model, fine-tuned and served, with no downloads:

```sh
heme train notes.txt my-model 500                       # train from scratch
heme generate my-model "Once upon" 100                  # sample from it
heme finetune my-model data.jsonl adapter --lora 8 --merge
heme serve my-model 8080                                # OpenAI-compatible API
```

Or bring a Hugging Face model directory (GPT-2, LLaMA, Mistral, Qwen2,
[details](docs/formats.md#model-directories)):

```sh
heme generate ./SmolLM2-135M-Instruct "The capital of France is" 40 --int8
```

## 🧩 Use it as a library

```sh
blood pkg add github:useCallback/heme --branch main --path heme --caps Scheduler,Fs
```

```blood
g.reset()                                  // reuses the last step's buffers
let vars = params.bind(mut g)
let inputs = g.input(x.dup())
let targets = g.input(y.dup())
let predicted = g.matmul(inputs, vars[w])
let loss = g.mse(predicted, targets)
g.backward(loss)
optimizer.step(mut params, g.grads_of(vars.view_of()).view_of())
```

[Build your own model](docs/custom-model.md) · [library guide](docs/library.md) ·
[runnable examples](examples/README.md)

**From other languages:** a C ABI with **Python, Node.js, C# and R** bindings,
tested in CI on Linux. [docs/bindings.md](docs/bindings.md)

## 📦 Everything in one library

| | What you get |
|---|---|
| **Tensors** | Broadcasting, reductions, threaded AVX2/FMA matrix multiply, convolution, pooling |
| **Autograd** | Arithmetic, activations, shape ops, norms, convolution, dropout, losses, fused attention and cross entropy |
| **Layers and models** | MLP, CNN, batch norm, RNN / GRU / LSTM, transformer encoder, BERT, ViT, GPT-2, LLaMA family |
| **Training** | AdamW, **Muon**, SGD, RMSprop, Adagrad; schedules, checkpoints, data loader, LoRA in PEFT format |
| **Reinforcement learning** | [PPO, A2C, DQN, SAC, TD3](docs/rl.md), imitation and offline RL, [self-play, DPO and GRPO](docs/rl-selfplay.md), actor-learner training |
| **Inference** | KV cache, int8, continuous batching, prefix reuse, speculative decoding, JSON mode and choices, top-k / top-p / min-p |
| **Serving** | Completions and chat with streaming, [OpenAI-compatible](docs/serving.md) |
| **Formats** | safetensors, PyTorch `.pt` (never executes pickles), GGUF incl. llama.cpp K-quants, ONNX, npy / npz |
| **Tokenizers** | Byte-level BPE (train too), WordPiece, Unigram, Metaspace, common chat templates |
| **DataFrame** | CSV, filter, sort, group-by, merge, pivot, datetimes, resample, rolling windows |
| **Maths** | Solve, inverse, Cholesky, SVD, QR, eigenvalues, pseudo-inverse, least squares, statistics, FFT |
| **GPU** | Experimental matrix multiply: OpenCL (tested) and CUDA (not yet run on hardware) |

```mermaid
flowchart LR
    subgraph Data
      T[Tokenizers] --> L[Data loader]
      F[DataFrame]
    end
    subgraph Core
      K[Tensor kernels<br/>AVX2 · threads] --> A[Autograd<br/>fused ops · buffer reuse]
      A --> N[Layers and models]
    end
    subgraph Ship
      E[Inference engine<br/>int8 · batching] --> S[OpenAI-compatible server]
      B[C ABI<br/>Python · Node · C# · R]
    end
    L --> N
    W[(safetensors · GGUF<br/>PyTorch · ONNX)] <--> N
    N --> E
    N --> B
```

## 🏎 Speed

Measured on a 6-core laptop CPU (AMD Ryzen 5 PRO 5650U, Windows). Lower is better.

```mermaid
xychart-beta
    title "SmolLM2-135M: seconds to generate 100 tokens"
    x-axis ["Transformers f32", "Heme f32", "Heme int8"]
    y-axis "seconds" 0 --> 10
    bar [8.9, 3.8, 1.9]
```

| Training step, CPU | Heme | PyTorch |
|---|---|---|
| 3.3M-parameter GPT, batch 8×128 | **384–410 ms** | 440–449 ms |
| 11M parameters, 32k vocabulary, batch 4×128 | 645–954 ms | 733–811 ms |

<sub>Three back-to-back alternating runs; this laptop varies from run to run, and
the large-vocabulary case is a toss-up. On other workloads PyTorch can be ahead,
clearly so on small matrix multiplies. Heme has not yet been compared with
llama.cpp or vLLM. Reproduce with `heme-checks bench` and
[`tools/bench.py`](tools/bench.py).</sub>

Loading a 260 MB model takes about 1.4 s, and speculative decoding roughly
halves generation time on repetitive text.

## ✅ Verified, not just claimed

| Check | What it compares |
|---|---|
| parity | GPT-2, LLaMA, Qwen2 logits, loss, every gradient and cached generation with Transformers |
| layers | Each layer, BERT and ViT: outputs and gradients with PyTorch |
| real model | SmolLM2-135M logits and greedy generation with Transformers |
| lora | Adapters and updates with PEFT |
| compat | Weight files, read and written both ways with the official libraries |
| onnx | PyTorch exports run by Heme, Heme exports run by ONNX Runtime |
| data | Tokenizers, DataFrame and maths with `tokenizers`, pandas, NumPy |

[How to run them](docs/testing.md). Model files are treated as untrusted input:
pickles are never executed and corrupt files are reported as errors.

## 🔭 Vision

Machine learning should not need a stack of languages. Heme aims to be a
framework where the kernel, the autograd, the model and the server are all code
you can read, change and ship as one binary, and that is fast because of it.

Where we want to take it, none of which works yet:

- **Small machines, real models:** memory-mapped f16 and 4-bit weights.
- **GPUs:** training and serving through the same API.
- **One reinforcement learning pipeline:** environments, imitation, self-play and
  preference tuning of language models. Today it is partial.
- **Many machines:** data-parallel training, remote rollouts, a serving tier.

The [roadmap](docs/roadmap.md) sets what exists, what is missing and the
contributor-sized steps in between.

> **Project status:** young and moving fast. Heme covers a focused part of what
> PyTorch, NumPy and pandas do, trains on the CPU only, and its APIs may change.
> Pin a commit for production.

## 🤖 Built for AI agents too

[`AGENTS.md`](AGENTS.md), [`llms.txt`](llms.txt) and two skills in
[`skills/`](skills) (`heme` to use it, `heme-dev` to change it) let a coding
agent work with Heme accurately. Copy them where your agent looks, for example
`mkdir -p .claude/skills && cp -r skills/* .claude/skills/`.

## 🤝 Contributing

Issues and pull requests are welcome: start with
[CONTRIBUTING.md](CONTRIBUTING.md), and run `scripts/check.sh` before you send
one. Security reports: [SECURITY.md](SECURITY.md). Licensed under [MIT](LICENSE).

<div align="center"><sub>If Heme is useful to you, a ⭐ helps others find it.</sub></div>
