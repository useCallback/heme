# Changelog

## Unreleased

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
