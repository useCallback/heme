# Roadmap and limitations

Heme 0.1.0 is a working core. It is not a replacement for PyTorch, Transformers,
NumPy or pandas.

## Speed

On the measured machine (Windows, 6 cores) a training step is on par with or
faster than PyTorch for the benchmarked GPT, and small matrix multiplies are
behind. Call `Graph.reset` between steps: a new graph each step pays for fresh
memory every time. Known costs:

- log-softmax and several less common ops, and the RMS norm gradient, run on one
  thread;
- every step copies the parameters into the graph;
- inference computes in f32 or int8 only, and its attention and norms are serial
  within a layer.

Against llama.cpp and vLLM, generation lacks: 4-bit quantization, memory-mapped
weights, GPU offload, paged attention, automatic prefix caching, draft-model
speculation, and constrained output. `serve` ignores `stop` and returns no
`usage`.

## Missing, roughly in order of usefulness

1. Speed: 4-bit and f16 weights kept as stored, borrowed parameters, faster
   int8 decode, memory-mapped loading.
2. More of `tokenizer.json`: NFKC, other split patterns, a Jinja subset.
3. f16 / bf16 and quantized tensors in memory.
4. GPU training, and CUDA tested on hardware.
5. LoRA with DoRA, dropout or biases; adapters in `generate`.
6. Bidirectional and stateful recurrent layers, attention dropout, transposed
   convolution, group norm.
7. More architectures (T5), rotary scaling, sliding windows.
8. Distributed training.
9. TensorFlow, Keras, TFLite and CoreML formats; IQ GGUF types and the
   tokenizer inside GGUF files.
10. More of NumPy and pandas: general eigenvectors, complex numbers, time
    zones, Parquet.
11. macOS and ARM; GPU loading on Linux.
