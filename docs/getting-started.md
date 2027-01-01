# Getting started

In a few minutes you will build the `heme` command, train a tiny language model
on a text file of your own, generate from it and serve it over HTTP. Nothing is
downloaded and Python is not needed.

## Requirements

| Platform | Needs |
|---|---|
| Linux x86-64 | Blood 0.0.28, Clang 16+, a CPU with AVX2 (Haswell, Zen or newer) |
| Windows 10/11 x86-64 | Blood 0.0.28, LLVM (`clang`, `lld-link`), MSVC Build Tools and Windows SDK |

macOS and ARM have not been tried. The GPU package is Windows only.

## Install Blood

Linux:

```sh
curl -fsSL https://blood-lang.org/install.sh | sh
export PATH="$HOME/.blood/bin:$PATH"
```

Windows: follow Blood's
[Windows guide](https://github.com/anomalyco/blood/blob/main/docs/windows-bootstrap.md).
If `clang` is not on `PATH`, set `BLOOD_CC` to the full path of `clang.exe`.

Check with `blood --version`.

## Build Heme

```sh
git clone https://github.com/useCallback/heme
cd heme
blood test                              # library tests, no Python needed
blood build heme_cli.main -o build/heme # add .exe on Windows
```

`scripts/install.sh` and `scripts/install.ps1` build the command and copy it to
`~/.local/bin` (`%LOCALAPPDATA%\heme\bin` on Windows). Set `PREFIX` to change it.

## First model

```sh
heme train some-text.txt my-model 300
heme generate my-model "The " 60
```

`train` prints its loss as it goes; lower is better. Then teach the model
something with a small file of examples, `data.jsonl`:

```json
{"prompt": "Q: What is Heme?\nA:", "completion": " A library."}
```

```sh
heme finetune my-model data.jsonl my-adapter --lora 8 --merge
heme generate my-adapter/merged "Q: What is Heme?\nA:" 20
heme serve my-model 8080
```

A model this small learns patterns, not facts. For sensible text, point
`generate` or `serve` at a downloaded Hugging Face model directory
([supported architectures](formats.md#model-directories)). See
[fine-tuning](training.md) and [serving](serving.md).

`train` needs at least 66 tokens of text; a few hundred kilobytes gives more
interesting results. The model is small (4 layers, width 128, context 64), so
expect text with the flavour of your input rather than sense.

`my-model` is a Hugging Face directory:

```python
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
model = AutoModelForCausalLM.from_pretrained("my-model")
tokenizer = PreTrainedTokenizerFast(tokenizer_file="my-model/tokenizer.json")
```

## Examples

```sh
blood run heme_examples.autograd.main    # fit a line with autograd and SGD
blood run heme_examples.dataframe.main   # CSV, group-by, sort, to tensor
blood run heme_examples.char_gpt.main    # train a character-level GPT
blood run heme_examples.models.main      # a CNN and an LSTM
blood run heme_examples.rl.main          # PPO on the cart-pole
```

## Which page next

| Goal | Page |
|---|---|
| Every command and option | [Command line](cli.md) |
| Write a model in Blood | [Build a custom model](custom-model.md) |
| Use Heme as a dependency | [Library guide](library.md) |
| Use Heme from Python or another language | [Bindings](bindings.md) |

## New to Blood?

Blood looks a little like Rust and is not Rust. The compiler ships its own
guide:

```sh
blood guide          # the language
blood guide traps    # what surprises people
blood guide std      # the standard library
```

Then `blood check` type-checks your code without building it. The
[library guide](library.md#blood-in-three-lines) has the few ideas you need to
read Heme's signatures.

## Troubleshooting

- **A build fails but the old program still runs.** Look for `ok: built` before
  trusting a binary.
- **`cannot find clang`**: set `BLOOD_CC`.
- **Illegal instruction**: the CPU lacks AVX2.
- **Out of memory loading a large model**: weights are held as f32, so an f16
  checkpoint needs about twice its file size. `--int8` shrinks the weights after
  loading.
- **Chat requests fail** (`chat is off`, or `no chat template`): the model has
  no template that Heme [recognises](formats.md#chat-templates).
  `/v1/completions` still works.

More examples (custom model, LoRA, sampling) are listed in
[examples/README.md](../examples/README.md). `scripts/check.sh` (or
`scripts\\check.ps1`) runs everything a contributor needs.
