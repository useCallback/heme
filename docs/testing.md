# Testing

Two layers: tests in Blood that run anywhere, and comparisons that hold Heme to
the libraries it mirrors. Before a pull request, `scripts/check.sh`
(`scripts\check.ps1`) runs check, lint, tests and the examples.

| You changed | Also run |
|---|---|
| a model or the engine | `parity`, `layers`, real model |
| layers or autograd ops | `layers`, `onnx` |
| a file format | `compat`, `gguf` |
| ONNX | `onnx` |
| the tokenizer | `tokenizers` |
| DataFrame or maths | `data` |
| training or LoRA | `lora` |

## Without Python

```sh
blood check     # types and ownership
blood lint
blood test      # gradients, optimizers, KV cache, formats, corrupt files, data
```

CI runs check and test on Linux and Windows, lint on Linux, and most of the
comparisons below on Linux (not `tokenizers` or the real-model check).

## Against the reference libraries

Install `tools/requirements.txt`, build the check program, then for each row run
the `make` step, the check, and `verify`, from the repository root.

```sh
pip install -r tools/requirements.txt
blood build heme_checks.main -o build/heme-checks     # .exe on Windows
```

| Make | Check | Verify |
|---|---|---|
| `python tools/parity.py make` | `heme-checks parity` | `python tools/parity.py verify` |
| `python tools/model_parity.py make` | `heme-checks layers` | |
| `python tools/compat.py make` | `heme-checks compat` | `python tools/compat.py verify` |
| `python tools/onnx_check.py make` (after parity) | `heme-checks onnx` | `python tools/onnx_check.py verify` |
| `python tools/data_check.py make` | `heme-checks data` | `python tools/data_check.py verify` |
| `python tools/lora_check.py make` | `heme-checks lora` | `python tools/lora_check.py verify` |
| `python tools/tokenizer_check.py make` (downloads 30 MB) | `heme-checks tokenizers` | `python tools/tokenizer_check.py verify` |
| `python tools/real_model.py` (downloads 270 MB) | `heme-checks logits build/real` | |
| `python tools/gguf_check.py make` | `heme-checks gguf` | `python tools/gguf_check.py verify` |
| download a llama.cpp `.gguf` | `heme-checks gguf model.gguf` | `python tools/gguf_check.py verify model.gguf` |

On Windows set `PYTHONUTF8=1`.

## Benchmarks

```sh
heme-checks bench
python tools/bench.py
```

## GPU

```sh
blood build heme_gpu_check.main -o build/heme-gpu-check.exe
```

CUDA has never run on real hardware. A report from an NVIDIA machine is welcome.
