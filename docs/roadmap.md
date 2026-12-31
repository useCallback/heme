# Roadmap and limitations

Heme 0.1.0 is a working core. It is not a replacement for PyTorch, Transformers,
NumPy or pandas.

## Speed

A training step is about twice as slow as PyTorch on the measured machine
(Windows), and small matrix multiplies are further behind. Known costs:

- every step allocates its tensors afresh, and on Windows a new buffer over about
  1 MB costs several times a reused one in page faults;
- gradients of matmul materialise transposed copies;
- elementwise ops and normalisation run on one thread;
- every graph copies the parameters into itself. Generation avoids this through
  `Engine`; training does not.

Against llama.cpp and vLLM, generation lacks: 4-bit quantization, memory-mapped
weights, GPU offload, paged attention, automatic prefix caching, speculative
decoding, and constrained output.

## Missing, roughly in order of usefulness

1. Speed: reused tensor buffers, borrowed parameters in the graph, parallel elementwise ops.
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
