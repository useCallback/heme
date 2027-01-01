# Using Heme from other languages

`capi/` exports a C ABI from a shared library. `bindings/` holds thin wrappers.

| Language | Folder | Status |
|---|---|---|
| C | `capi/heme.h`, `capi/example.c` | run on Windows x64 and in Linux CI |
| Python | `bindings/python` | tested on Windows x64 and in Linux CI |
| Node.js | `bindings/node` | tested on Windows x64 and in Linux CI |
| C# | `bindings/csharp` | tested in Linux CI with .NET 8 |
| R | `bindings/r/heme` | tested in Linux CI |

Nothing here has run on macOS.

## In Python

After building the library (below):

```python
import heme

with heme.Model("path/to/model") as m:
    print(m.generate("The ", max_tokens=20, temperature=0.8, top_k=40))
```

Set `PYTHONPATH` to `bindings/python` or `pip install ./bindings/python`. Outside
a repository checkout, set `HEME_LIB` to the built library. Failures raise
`heme.HemeError`.

## Build

```sh
blood build heme_capi --emit cdylib -o build/libheme_c.so     # Linux
blood build heme_capi --emit cdylib -o build/libheme_c.dylib  # macOS
blood build heme_capi --emit cdylib -o build/heme_c.dll       # Windows
```

Look for `ok: built`: a failed build leaves the old library. After changing an
export, add `--emit-header capi/heme.h` and commit the header.

Test with a tiny model:

```sh
blood build heme_cli.main -o build/heme
build/heme train README.md build/tiny 20
python bindings/python/tests/test_heme.py build/tiny
(cd bindings/node && npm install && HEME_MODEL=../../build/tiny npm test)
```

## What is exposed

| Group (`heme_` prefix) | Does |
|---|---|
| `model_*` | load a GPT-2, LLaMA, Mistral or Qwen2 directory or a `.gguf` file, optionally int8; info; encode, decode |
| `generate_text` | prompt in, continuation out |
| `session_*` | token-level generation keeping the KV cache (streaming), speculative decoding, stop flag |
| `chat_render` | the chat templates Heme recognises; messages as JSON |
| `logits` | after the last token, or at every position |
| `tokenizer_*` | a `tokenizer.json` on its own |
| `embedder_*`, `embed` | BERT: mean, first-token or pooler vector, not normalised |
| `tensors_*` | read safetensors, PyTorch, GGUF, NPZ or a model directory; write safetensors |
| `finetune` | full or LoRA fine-tuning of a model directory on text or `.jsonl` |

Not exposed: training from scratch (use `heme train`), checkpoint resume and
most training settings, batched generation, the DataFrame, ONNX, autograd, GPUs.

A `.gguf` model has no tokenizer here: load a `tokenizer.json` separately, and
note that stop tokens and chat templates are not read for it.

## Conventions

- **Strings** are a UTF-8 pointer and a byte length, not NUL-terminated.
- **Failure is 0**, for handles and status codes alike. Fallible calls take
  `uint8_t *err, size_t err_len` and write a NUL-terminated message there. Zero
  the buffer first: if it stays empty, `blood_last_trap_code()` and
  `blood_last_trap_msg()` say whether the library trapped.
- **Handles** (`uint64_t`) belong to the caller. Free each with its own
  `heme_*_free`. Unknown, freed or wrong-type handles are refused.
- **Results** are buffer handles: `heme_buffer_info` gives the kind (1 bytes,
  2 `uint64_t` ids, 3 floats) and element count, `heme_buffer_read_*` copies it
  out, `heme_buffer_free` releases it.
- **Threads:** different handles may be used in parallel. One handle serves one
  call at a time; an overlapping call fails instead of waiting. A session locks
  its model while generating.
- `heme_abi_version()` is 1. It changes when a signature or meaning changes.

## Limits

- A trap is an internal bug or resource failure, not an expected error. The call
  returns 0 and the process carries on, but the handle it was using is lost and
  its memory leaks. Reload it.
- Running out of memory has not been tested.
- `finetune` runs to completion inside one call: no progress or cancellation.
- Generation has no callback. Stream by calling `heme_session_generate` with a
  small count.
- Struct names in the header follow Blood's export scheme
  (`heme_capi_Sampling`).

## WebAssembly and browsers

Checked with Blood 0.0.28 and `--target wasm32-unknown-unknown`:

- **This C ABI does not build for browsers.** It reads and writes files, and the
  link fails on undefined `close`, `unlink`, `getentropy` and others.
- **The library itself does.** A throwaway export that trained a small
  tokenizer, built a random GPT-2 and generated from it compiled to a 360 kB
  module with no imports, and ran under Node's `WebAssembly`. It was not tried
  in a browser.

A browser build therefore needs its own package that loads from bytes
(`heme.parse_gguf_model`, `heme.Tokenizer.from_json`) instead of paths. That
package does not exist yet. It would be single-threaded, need SIMD128, and hold
the model in 32-bit memory. Linking needs `wasm-ld` from LLVM 23 or newer.
