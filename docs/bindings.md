# Using Heme from other languages

`capi/` exports a C ABI from a shared library. `bindings/` holds thin wrappers.

| Language | Folder | Status |
|---|---|---|
| C | `capi/heme.h`, `capi/example.c` | run on Windows x64 and in Linux CI |
| Python | `bindings/python` | tested on Windows x64 and in Linux CI |
| Node.js | `bindings/node` | tested on Windows x64 and in Linux CI |
| C# | `bindings/csharp` | tested in Linux CI with .NET 8 |
| R | `bindings/r/heme` | tested in Linux CI |

The table is about the bindings' full tests. The release packages are also
installed and smoke-tested on Linux x86-64 and arm64, Windows x86-64 and macOS
arm64.

## Install a released package

No Blood needed. Releases after 0.1.0 attach these packages, each with the
native library inside. Replace `X.Y.Z` with a version from the
[releases page](https://github.com/useCallback/heme/releases).

```sh
BASE=https://github.com/useCallback/heme/releases/download/vX.Y.Z
```

**Python** 3.9 or later. Pick the wheel for your system:

```sh
pip install $BASE/heme-X.Y.Z-py3-none-manylinux_2_28_x86_64.whl    # Linux x86-64
pip install $BASE/heme-X.Y.Z-py3-none-manylinux_2_28_aarch64.whl   # Linux arm64
pip install $BASE/heme-X.Y.Z-py3-none-win_amd64.whl                # Windows x86-64
```

```sh
pip install $BASE/heme-X.Y.Z-py3-none-macosx_12_0_arm64.whl       # macOS, Apple silicon
```

**Node.js** 18 or later. One tarball serves all platforms:

```sh
npm install $BASE/heme-X.Y.Z.tgz
```

npm also fetches `koffi` from the npm registry. Browsers are not supported: this
is a native library, and the C ABI does not build for WebAssembly
([below](#webassembly-and-browsers)).

**.NET** 8 (the package targets `netstandard2.0`). NuGet cannot install from a
URL, so download the file into a folder and use that as a source:

```sh
curl -L --create-dirs -o packages/Heme.X.Y.Z.nupkg $BASE/Heme.X.Y.Z.nupkg
dotnet add package Heme --version X.Y.Z --source "$PWD/packages"
```

.NET Framework has not been tried with the package.

**R** 4.0 or later, with a C compiler (Rtools on Windows): the tarball is a
source package that compiles a small glue file and carries the libraries.

```r
install.packages("jsonlite")
install.packages("https://github.com/useCallback/heme/releases/download/vX.Y.Z/heme_X.Y.Z.tar.gz",
                 repos = NULL, type = "source")
```

`SHA256SUMS.txt` in the release has the checksum of every file.

### Requirements

| Platform | Needs |
|---|---|
| Linux x86-64 | glibc 2.28 or later; a CPU with AVX2 (`x86-64-v3`) |
| Linux arm64 | glibc 2.28 or later |
| Windows x86-64 | a CPU with AVX2; the Microsoft Visual C++ runtime (`VCRUNTIME140.dll`) |
| macOS arm64 | Apple silicon, macOS 12 or later (built on 15, not tried on older) |

There are no packages for Intel Macs, Windows on ARM or musl Linux (Alpine).
On an x86-64 CPU without AVX2 the process dies with an illegal instruction; build
from source with `BLOOD_CPU=generic` instead. The libraries are CPU only.

### In Python

```python
import heme

with heme.Model("path/to/model") as m:
    print(m.generate("The ", max_tokens=20, temperature=0.8, top_k=40))
```

Failures raise `heme.HemeError`. `HEME_LIB` overrides the packaged library.

## Build

```sh
blood build heme_capi --emit cdylib -o build/libheme_c.so     # Linux
blood build heme_capi --emit cdylib -o build/libheme_c.dylib  # macOS
blood build heme_capi --emit cdylib -o build/heme_c.dll       # Windows
```

Look for `ok: built`: a failed build leaves the old library. After changing an
export, add `--emit-header capi/heme.h` and commit the header.

From a checkout, Python and Node find `build/` by themselves (`pip install -e
bindings/python`, or set `PYTHONPATH` to `bindings/python`); elsewhere set
`HEME_LIB`.

Test with a tiny model:

```sh
blood build heme_cli.main -o build/heme
build/heme train README.md build/tiny 20
python bindings/python/tests/test_heme.py build/tiny
(cd bindings/node && npm install && HEME_MODEL=../../build/tiny npm test)
```

## Releasing the packages

`.github/workflows/release.yml` builds the library on each platform (Linux inside
`manylinux_2_28`), packs it with `bindings/package.sh`, then installs every
package on a clean runner or container with `bindings/smoke/run.sh`. A `vX.Y.Z`
tag (no suffix) sets the package versions and publishes the GitHub
release only if all of that passes. A dry run builds and tests without
publishing:

```sh
gh workflow run release.yml --ref <branch>
```

### Publishing to registries

Off by default. The names `heme` (PyPI, npm) and `Heme` (NuGet) were unclaimed
on 2027-01-01; that reserves nothing. Each registry is turned on separately, and
runs only for a tag, after the GitHub release.

Set these under the repository's Settings. Variables and secrets are under
*Secrets and variables → Actions*; environments are under *Environments*. The
jobs use environments named `pypi`, `npm` and `nuget`: create them first, and add
required reviewers to them to approve each publish by hand.

**PyPI** (trusted publishing, no secret):

1. On pypi.org, *Your account → Publishing → Add a new pending publisher*:
   project `heme`, owner `useCallback`, repository `heme`, workflow
   `release.yml`, environment `pypi`.
2. Add the repository variable `PUBLISH_PYPI` = `true`.

**npm:**

1. On npmjs.com create a granular access token that may publish packages (for the
   first release it cannot be limited to `heme`, which does not exist yet), and
   that bypasses two-factor authentication.
2. Add it as the secret `NPM_TOKEN` in the `npm` environment.
3. Add the repository variable `PUBLISH_NPM` = `true`.

Check npm's current token lifetime limits: the token will need renewing. Once the
package exists, npm's trusted publishing can replace it.

**NuGet:**

1. On nuget.org create an API key with the *Push* scope and glob `Heme`.
2. Add it as the secret `NUGET_API_KEY` in the `nuget` environment.
3. Add the repository variable `PUBLISH_NUGET` = `true`.

A published version cannot be replaced on any of the three. R is not published
to CRAN.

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
