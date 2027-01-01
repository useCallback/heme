# Architecture

How the code is organised and why. Read this before changing Heme; the
[roadmap](roadmap.md) says what is wanted next.

```mermaid
flowchart TD
    CLI[cli: heme command and server] --> LIB
    CAPI[capi: C ABI] --> LIB
    CHECKS[checks and examples] --> LIB
    BIND[bindings: Python, Node.js, C#, R] --> CAPI
    GPU[gpu: OpenCL, CUDA] --> LIB[heme: the library]
```

## Packages

| Folder | Package | Contents |
|---|---|---|
| `heme/` | `heme` | the library; no `main`, no FFI |
| `cli/` | `heme_cli` | the `heme` command |
| `gpu/` | `heme_gpu` | OpenCL and CUDA through runtime loading (FFI) |
| `capi/` | `heme_capi` | the C ABI, built as a shared library |
| `bindings/` | | wrappers over the C ABI |
| `tools/` | | the Python half of the comparisons |
| `checks/` | `heme_checks` | cross-checks and benchmarks |
| `gpu-check/` | `heme_gpu_check` | GPU against CPU |
| `examples/` | `heme_examples` | small programs |

## Library layout

```
tensor/    Tensor, broadcasting ops, matmul, SIMD maths, conv, random
autograd/  Graph (the tape) and backward
nn/        Params, layers: attention, encoder, convolution, recurrent
models/    GPT-2, LLaMA, BERT, ViT, CNN, KV cache, generation, checkpoints
infer/     the inference engine: fused attention, int8, batching, sampling
optim/     AdamW, Muon, SGD, clipping, schedules
train/     fine-tuning, LoRA, checkpoints, batches, more optimizers
rl/        environments, REINFORCE, DQN, PPO
io/        safetensors, npy, pickle/zip, GGUF, protobuf
onnx/      parse, evaluate, export
text/      tokenizer
frame/     DataFrame
math/      linear algebra, decompositions, statistics, FFT
tests/     tests
```

Two paths run a language model. Training builds a `Graph` through
`models/`; generation compiles the weights into an `infer.Engine`, which has no
graph. A new architecture needs both, and the parity check holds them to the
same answers.

## Decisions

- **The tape is an arena.** `Graph` keeps values, ops and gradients in vectors;
  `Var` is an index. No reference counting, and backward is one reverse loop.
- **Buffers are reused.** `Graph.reset` keeps the last step's allocations, and
  attention is one fused operation.
- **One dtype.** f32 everywhere keeps every kernel single. Loaders convert.
- **Hugging Face names and layouts.** Parameters are named as in Transformers, so
  checkpoints load without a mapping table. GPT-2 linear weights are `[in, out]`
  (Conv1D); LLaMA's are `[out, in]`.
- **GEMM** is a BLIS-style packed 6x16 AVX2+FMA microkernel, split by rows across
  threads.
- **The KV cache** is passed into the forward pass, which appends to it. Training
  passes use a disabled cache.
- **GPU drivers are loaded at run time**, so nothing GPU-related is needed to
  build, and a machine without a driver gets an error instead of failing to start.

## Adding an operation

1. A variant in `Op` and a `Graph` method (`autograd/graph.blood`).
2. Its gradient in `propagate` (`autograd/backward.blood`).
3. Its inputs and ONNX form in `onnx/export.blood`.
4. A case in the finite-difference test (`tests/core_tests.blood`).

The compiler enforces 2 and 3, since the matches are exhaustive.
