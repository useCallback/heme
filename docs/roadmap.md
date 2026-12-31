# Roadmap and limitations

Heme 0.1.0 is a working core. It is not a replacement for PyTorch, Transformers,
NumPy or pandas.

## Speed

Heme is about 2.7x slower than PyTorch per training step and 1.2x to 3x slower at
matrix multiply on the measured machine. Known costs:

- the matmul kernel is well short of MKL/oneDNN, most of all for small matrices;
- gradients of matmul materialise transposed copies;
- elementwise ops and normalisation are mostly single-threaded and scalar;
- every graph copies the parameters into itself, which also makes generation with
  large models slow and memory hungry.

## Missing, roughly in order of usefulness

1. Speed: borrowed parameters in the graph, parallel elementwise ops, better GEMM.
2. More tokenizers: pre-tokenizer sequences, WordPiece, SentencePiece.
3. f16 / bf16 and quantized tensors in memory.
4. GPU training, and CUDA tested on hardware.
5. Data loaders, optimizer checkpoints, LoRA.
6. Convolution gradients, dropout, batch norm.
7. More architectures (BERT, T5, ViT), rotary scaling, sliding windows.
8. Distributed training.
9. TensorFlow, Keras, TFLite and CoreML formats; K-quantized GGUF.
10. More of NumPy and pandas: SVD, QR, general eigenvalues, time series, Parquet.
11. macOS and ARM; GPU loading on Linux.
