# Roadmap

Where Heme is going, what works today, what is missing, and which pieces you can
pick up.

Only [What exists today](#what-exists-today) describes working code. Everything
in [Vision](#vision) and [The plan](#the-plan) is intent: it has no dates and no
guarantees.

## Vision

**Machine learning should not need a stack of languages.** Today a model is
usually written in Python, computed in C++ and CUDA, tokenized in Rust and
served by yet another program. Heme's goal is one language from the matrix
kernel to the HTTP response:

- **Readable all the way down.** Jump from `Trainer.train_step` to the gradient
  of attention to the 6x16 matrix kernel without leaving Blood or your editor.
- **One binary to ship.** Train, fine-tune, evaluate and serve from a single
  native executable that you copy to a machine and run.
- **Fast because it is whole.** When the compiler sees the model, the autograd
  and the server together, fusion, buffer reuse and batching are ordinary code.
- **Honest effects.** A Blood signature says whether a function touches files,
  the network or threads. A model loader that cannot open a socket is a property
  the compiler checks.
- **The whole reinforcement learning loop in one place.** Environment, policy,
  rollout, learner and reward model in one process, then across many machines:
  from cart-pole to games to preference-tuning a language model.

The long-term picture: a laptop fine-tunes and serves a useful open model with
no Python installed, the same code scales to a rack of GPUs, and a newcomer can
read how every part of it works.

## Principles

1. **Correct before fast, and shown to be.** Behaviour that mirrors another
   library is compared with that library: outputs, gradients, files.
2. **Refuse, do not approximate.** An unsupported option is an error with a
   message, not a model that answers slightly wrong.
3. **Model files are untrusted.** No code execution, bounded work, errors
   instead of traps.
4. **Claims are reproducible.** A speed or compatibility statement comes with
   the command that reproduces it. What has not run is not called working.
5. **Few moving parts.** No build system beyond `blood`, no dependencies, and
   drivers loaded at run time.
6. **The library is the product.** The command, the server and the bindings use
   the same public API you do.

## What exists today

| Area | Works now | Notes |
|---|---|---|
| Tensors | f32, broadcasting, reductions, statistics, threaded AVX2/FMA matrix multiply, convolution, pooling | x86-64 with AVX2 only |
| Autograd | reverse mode on a reusable tape; fused attention and cross entropy | no higher-order gradients |
| Layers | linear, MLP, 1-D and 2-D convolution, batch/layer/RMS norm, RNN, GRU, LSTM, transformer encoder | |
| Models | GPT-2, LLaMA, Mistral, Qwen2, BERT, ViT, a small CNN | see [model directories](formats.md#model-directories) for what is refused |
| Training | AdamW, Muon, SGD; RMSprop and Adagrad in `Trainer`; schedules, gradient accumulation, resumable checkpoints, LoRA and rsLoRA in PEFT format | CPU only |
| Reinforcement learning | `Environment` trait, cart-pole, grid world, REINFORCE, DQN, PPO | partial: discrete actions, one environment at a time |
| Inference | KV cache, int8, batched generation, sessions you can fork and rewind, prompt-lookup speculation, top-k / top-p / min-p / repetition penalty, JSON and choice constraints | |
| Serving | completions and chat, streaming, `stop`, `usage`, JSON mode, `guided_choice`, continuous batching, prefix reuse | localhost only |
| Files | safetensors, PyTorch `.pt`, GGUF (including llama.cpp K-quants, dequantized), npy/npz, ONNX run and export | |
| Text | BPE (with training), WordPiece, Unigram, recognised chat templates | Jinja is not interpreted |
| Data and maths | DataFrame with CSV and time series, linear algebra, FFT | |
| GPU | experimental matrix multiply, OpenCL and CUDA, Windows | the models do not use it; **CUDA has never run** |
| Bindings | C ABI with Python, Node.js, C# and R wrappers | inference, tokenizers, tensors, fine-tuning |
| Checks | gradients by finite differences; comparisons with PyTorch, Transformers, PEFT, ONNX Runtime, `tokenizers`, pandas, NumPy | [testing.md](testing.md) |

## Where the gaps are

Heme is young (0.2.0). It does not replace PyTorch,
llama.cpp or vLLM.

### Compared with PyTorch

| Gap | In Heme today |
|---|---|
| GPU and accelerator training | CPU only |
| Dtypes and mixed precision | f32 tensors only; no f16, bf16, integer or complex tensors |
| Distributed training | none |
| Your own differentiable op | `Op` is a closed enum: a new op is a change to the library |
| Graph compilation | none; a few hand-written fused ops |
| Higher-order gradients | none |
| Layer coverage | no group norm, transposed convolution, bidirectional or stateful recurrence, attention dropout |
| Architectures | no T5, no rotary scaling (Llama 3.1+), no sliding window |

### Compared with llama.cpp

| Gap | In Heme today |
|---|---|
| 4-bit inference | Q4 to Q6 files load but are dequantized to f32 |
| Memory-mapped weights | files are read into memory |
| GPU offload | none |
| CPU coverage | AVX2 only: no AVX-512 or NEON kernels, no macOS or ARM |
| Tokenizer inside GGUF | not read; a model directory is needed to tokenize |
| Constrained output | JSON objects and fixed choices; no schemas or grammars |
| Prebuilt binaries | none: you build from source |

### Compared with vLLM

| Gap | In Heme today |
|---|---|
| Multi-GPU serving | none |
| Paged KV cache | each session grows its own buffers |
| Prefix caching | reuses the best of the last 4 finished requests |
| Draft-model speculation | prompt lookup only |
| API coverage | no `n`, `logprobs`, tool calls or keep-alive |
| Operations | no metrics, authentication or TLS |
| Many adapters on one base model | adapters must be merged first |

### Compared with other Blood libraries

Blood already has more than one machine learning project, and the ecosystem is
better for it.
[Marrow](https://github.com/codepawl/marrow) is the closest. According to its
README (read in January 2027) it has things Heme lacks: CUDA and Apple Metal
backends, training with weights on the GPU, INT4 conversion, FP16, a
distributed training example, release bundles and an MCP server. We have not
benchmarked either against the other, so we make no speed claim.

Heme's emphasis is breadth on the CPU (model formats, tokenizers, DataFrame,
maths, ONNX, reinforcement learning) and comparison against the reference
libraries.

### Known costs

- A training step copies the parameters into the graph.
- Log-softmax, several less common ops and the RMS norm gradient run on one
  thread.
- Inference computes in f32 or int8; attention is parallel across heads and
  rows, normalisation is serial.
- Small matrix multiplies are behind PyTorch on the measured machine.

## The plan

Phases are a suggested order, not a schedule; items within a phase are
independent unless marked. Sizes: **S** a few files, one sitting; **M** a
feature with tests and docs; **L** design first, open an issue.

Every item is done only when it is tested, documented and, where it mirrors
another library, compared with it.

### Phase 1: lighter and faster on one CPU

| ID | Item | Size | Start at |
|---|---|---|---|
| P1.1 | Borrow parameters in the graph instead of copying them each step | M | `heme/nn/params.blood`, `autograd/graph.blood` |
| P1.2 | Thread log-softmax and the RMS norm gradient | S | `autograd/backward.blood`, `tensor/parallel.blood` |
| P1.3 | Memory-mapped safetensors and GGUF loading | M | `heme/io/` |
| P1.4 | f16 and bf16 weights kept as stored for inference | M | `infer/linear.blood` |
| P1.5 | 4-bit weights and kernels (GGUF Q4_0 first) | L | `infer/linear.blood`, `io/gguf.blood` |
| P1.6 | Faster int8 decode; parallel normalisation in the engine | M | `infer/` |
| P1.7 | A benchmark against llama.cpp with a script anyone can run | S | `tools/`, `checks/bench.blood` |
| P1.8 | AVX-512, then NEON kernels (unlocks ARM) | L | `heme/tensor/` |

### Phase 2: models and tools people expect

| ID | Item | Size | Start at |
|---|---|---|---|
| P2.1 | Rotary scaling for Llama 3.1+ | S | `models/llama.blood`, `infer/engine.blood` |
| P2.2 | Sliding-window attention for Mistral | M | `models/llama.blood`, `infer/engine.blood` |
| P2.3 | NFKC and more `split` patterns | S | `heme/text/` |
| P2.4 | Read the tokenizer stored in a GGUF file | M | `io/gguf.blood`, `text/load.blood` |
| P2.5 | A Jinja subset for chat templates | L | `text/chat.blood` |
| P2.6 | JSON schemas and grammars (choices and JSON objects are done) | L | `infer/sampling.blood` |
| P2.7 | `logprobs` and `n` in the server | S | `cli/serve.blood`, `cli/http.blood` |
| P2.8 | Load LoRA adapters in `generate` and `serve` | S | `cli/`, `train/lora.blood` |
| P2.9 | Group norm, transposed convolution, bidirectional recurrence | S each | `heme/nn/` |
| P2.10 | DoRA and adapter dropout | M | `train/lora.blood` |
| P2.11 | Prebuilt Linux and Windows binaries on each release | S | `.github/workflows/` |
| P2.12 | macOS support | M | `.github/workflows/`, `capi/` |

### Phase 3: dtypes and GPU

| ID | Item | Size | Depends on |
|---|---|---|---|
| P3.1 | Run CUDA on real hardware and report or fix what breaks | S | an NVIDIA machine |
| P3.2 | GPU loading on Linux (`libOpenCL`, `libcuda`) | M | |
| P3.3 | A design for tensors with a dtype and a device | L | |
| P3.4 | GPU matrix multiply behind `Tensor.matmul` | M | P3.3 |
| P3.5 | GPU kernels for a full GPT training step | L | P3.4 |
| P3.6 | Mixed-precision training | L | P3.5 |
| P3.7 | GPU inference with a paged KV cache | L | P3.5 |

### Phase 4: the full reinforcement learning pipeline

Reinforcement learning is **partial** today: three algorithms on small
environments, CPU, one environment at a time. The direction is one pipeline:

```mermaid
flowchart LR
    E[Environments] --> R[Rollouts]
    R --> B[Replay or dataset]
    D[Demonstrations] --> B
    B --> L[Learner]
    L --> P[Policy]
    P --> R
    P --> V[Evaluation and self-play league]
    V --> P
```

| ID | Item | Size |
|---|---|---|
| P4.1 | **Environments:** vectorised stepping, continuous and multi-discrete actions, wrappers, more classic tasks | M |
| P4.2 | **Imitation:** demonstration files, behaviour cloning, then DAgger | M |
| P4.3 | **Self-play:** two-player environments, opponent pools, ratings, search-guided training | L |
| P4.4 | **Offline and model-based methods** on the same buffers | L |
| P4.5 | **Language models:** rewards over generated text, preference optimisation (DPO), then PPO-style and group-relative updates with LoRA | L |
| P4.6 | **Reproducibility:** seeds, checkpoints and evaluation reports for every algorithm | M |
| P4.7 | **Distributed actors and learners** (needs phase 5) | L |

### Phase 5: many machines

| ID | Item | Size |
|---|---|---|
| P5.1 | A transport for tensors between processes, over `std.sys.Net` | M |
| P5.2 | All-reduce and data-parallel training | L |
| P5.3 | Remote rollout workers for reinforcement learning | M |
| P5.4 | Tensor and pipeline parallelism for models too big for one device | L |
| P5.5 | A serving tier: several engines behind one endpoint, with metrics | L |

### Alongside every phase

More of NumPy and pandas (general eigenvectors, complex numbers, time zones,
Parquet), more formats (IQ GGUF types, TensorFlow, Keras, TFLite, CoreML), a
browser build ([where it stands](bindings.md#webassembly-and-browsers)), fuzzing
the parsers, and better docs.

## Pick something up

1. Choose an item; open an issue naming its ID before starting an **M** or **L**.
2. Read [CONTRIBUTING](../CONTRIBUTING.md) and [architecture](architecture.md).
3. Send one change, with its test and docs.

Missing something you need? Open a feature request and say what you are trying to
build. Real use decides the order.
