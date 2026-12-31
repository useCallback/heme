# Changelog

## Unreleased

- GGUF: the Q2_K to Q6_K K-quants and Q5_0/Q5_1; llama.cpp LLaMA and Qwen2
  files load as models (`load_model("x.gguf")`, configuration from the file).
- `heme.linalg`: SVD, QR, general eigenvalues, pseudo-inverse, least squares,
  norms; more tensor reductions and statistics.
- DataFrame: datetime columns, resample, rolling, pivot, concat, missing-value
  filling and dropping, `describe_all`. `Column` has a new `Time` variant and
  `Agg` four new ones.
- `Engine`: inference without the autograd graph, int8 weights, continuous
  batching, reusable sessions. SmolLM2 generation went from 1.5 s a token to
  about 26 tokens a second (53 with int8).
- `top_p`, `min_p` and repetition penalty; `heme generate` takes sampling
  options and stops at the end-of-sequence token.
- Faster CPU training: matmul 1.5-2x at model shapes, vectorised normalisation,
  element-wise ops and AdamW, and fewer copies in the backward pass.

## 0.1.0 (2026-12-31)

First release.

- f32 tensors, threaded AVX2 matmul, 2-D convolution and pooling
- reverse-mode autograd, AdamW, SGD
- GPT-2 and LLaMA / Mistral / Qwen2 with a KV cache
- safetensors, PyTorch, GGUF, npy/npz and ONNX
- byte-level BPE tokenizer, DataFrame, linear algebra
- `heme` command: train, generate, info, convert, export
- OpenCL matrix multiply; CUDA written but untested
