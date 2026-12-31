# Changelog

## Unreleased

- `heme serve`: OpenAI-compatible completions with streaming, continuous
  batching and prefix reuse.
- Building your own models: gradients for 1-D and 2-D convolution and pooling,
  batch norm, dropout, MSE, BCE-with-logits and Huber losses; `Mlp`, `Conv1d`,
  `Conv2d`, `BatchNorm`, `Rnn`, `Gru`, `Lstm` and `TransformerEncoder` layers;
  BERT and ViT (loading Hugging Face checkpoints) and a small CNN. Outputs and
  gradients are compared with PyTorch and Transformers. ONNX export covers
  convolution and pooling.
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
