# Roadmap and limitations

Heme 0.1.0 is a working core. It is not a replacement for PyTorch, Transformers,
NumPy or pandas.

## Speed

A training step is usually a little slower than PyTorch on the measured machine
(Windows), and small matrix multiplies are further behind. Call `Graph.reset`
between steps: a new graph each step pays for fresh memory every time. Known
costs:

- gradients of matmul materialise transposed copies;
- layer and RMS norm, log-softmax and several less common ops run on one thread;
- every step copies the parameters into the graph.

Against llama.cpp and vLLM, generation lacks: 4-bit quantization, memory-mapped
weights, GPU offload, paged attention, automatic prefix caching, draft-model
speculation, and constrained output.

## Missing, roughly in order of usefulness

1. Speed: transpose-free matmul gradients, borrowed parameters, parallel norms.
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
