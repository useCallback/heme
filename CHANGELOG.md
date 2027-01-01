# Changelog

## Unreleased

## 0.3.0 (2027-01-01)

- `--lora DIR` for `generate` and `serve` adds a PEFT adapter at load time.
  `serve` now takes its options in any order.
- Constrained output: `heme generate --json` and `--choice`, the server's
  `response_format` and `guided_choice`, and `Engine.generate_constrained` in
  the library. `Tokenizer.pieces` gives the bytes of every token.

## 0.2.0 (2027-01-01)

- Releases attach Linux and Windows binaries, Python wheels, an npm tarball, a
  NuGet package and an R source package with the native library.
- Reinforcement learning: Pendulum, MountainCar, bandits, vectorized environments
  and wrappers; A2C, SAC, TD3 and double, n-step and prioritized DQN; behaviour
  cloning, DAgger, GAIL, CQL and rewards learned from preferences; V-trace
  actor-learner training on threads or over TCP. `Ppo.collect` and `Ppo.learn`
  are public and use a new `Rollout` type.
- Self-play: a `BoardGame` trait, Tic-tac-toe and Connect Four, MCTS, AlphaZero
  training with parallel game generation, an Elo-rated opponent league and
  evolution strategies.
- Reinforcement learning for language models: DPO, GRPO, a reward model from
  preference pairs and JSONL preference loading, with LoRA support.
- `heme generate` and `serve` accept a `.gguf` file, with `tokenizer.json` beside it.
- Release binaries for Linux and Windows, with checksums.
- `heme serve` supports `stop` and reports `usage`.
- The matrix multiply reads transposed operands through strides and packs across
  threads: matmul gradients no longer copy or transpose their inputs, and
  prompts of 12 tokens or more are processed with it.
- Examples for LoRA, custom models and sampling; `scripts/check.sh` and
  `check.ps1`; issue and pull request templates.
- A C ABI (`capi/`) with Python, Node.js, C# and R bindings.
- Cross entropy is one fused op, and layer norm, RMS norm and AdamW run across
  threads. With a 32k vocabulary a training step takes about half as long.
  `AdamW.step` and `Graph.cross_entropy` now need `std.tasks.Tasks`.
- `Muon` optimizer, following `torch.optim.Muon`.
- Models load several times faster (no throwaway random initialisation).
- Speculative decoding by prompt lookup (`heme generate --speculate`,
  `Engine.generate_speculative`).
- Training is much faster: `Graph.reset` reuses the buffers of the last step,
  attention is one fused operation, and transposes, slices and activations run
  across threads. Several graph ops now need `std.tasks.Tasks`.
- `heme serve`: OpenAI-compatible completions and chat completions with streaming, continuous
  batching and prefix reuse.
- Building your own models: gradients for 1-D and 2-D convolution and pooling,
  batch norm, dropout, MSE, BCE-with-logits and Huber losses; `Mlp`, `Conv1d`,
  `Conv2d`, `BatchNorm`, `Rnn`, `Gru`, `Lstm` and `TransformerEncoder` layers;
  BERT and ViT (loading Hugging Face checkpoints) and a small CNN. Outputs and
  gradients are compared with PyTorch and Transformers. ONNX export covers
  convolution and pooling.
- Training: `heme finetune` (all weights, or LoRA in PEFT's format) and
  `heme merge`, resumable checkpoints, gradient accumulation, RMSprop, Adagrad,
  schedules, a shuffled batch loader for text and JSON lines, and reinforcement
  learning (REINFORCE, DQN, PPO, cart-pole and grid world).
- Tokenizers: WordPiece, Unigram, Metaspace, normalizers, pre-tokenizer
  sequences and chat templates for common formats. `Tokenizer.encode` now adds
  the post-processor's special tokens, as Hugging Face does.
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
