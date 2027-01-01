# Command line

One executable does everything here; [build it](getting-started.md#build-heme)
once. `<model dir>` is a Hugging Face directory (`config.json`, safetensors
weights, `tokenizer.json`).

```sh
heme train notes.txt my-model 500                  # a small model from scratch
heme generate my-model "Once" 50 --temperature 0   # the likeliest tokens
heme finetune my-model data.jsonl out --lora 8     # adapt it
heme merge my-model out merged                     # adapter into the model
heme info merged                                   # tensors and parameter count
heme convert merged weights.gguf                   # another weight format
heme export merged model.onnx                      # GPT-2 only
heme serve merged 8080 --int8                      # OpenAI-compatible server
```

| Command | Does |
|---|---|
| `heme train <text file> <model dir> [steps]` | Train on a text file (default 500 steps). Resumes if the directory holds a model. |
| `heme finetune <model dir> <data> <out dir>` | Train an existing model further, all weights or LoRA adapters. Options in [training.md](training.md#command). |
| `heme merge <model dir> <adapter dir> <out dir>` | Add a PEFT LoRA adapter into its base model. |
| `heme generate <model dir> <prompt> [tokens]` | Continue a prompt (default 100 tokens; temperature 0.8, top-k 40). Options below. |
| `heme info <file or model dir>` | List tensor names, shapes and the parameter count. |
| `heme convert <file or model dir> <out>` | Rewrite weights in the format of `<out>`'s extension. |
| `heme serve <model dir> [port] [--int8]` | OpenAI-compatible server on 127.0.0.1 ([serving.md](serving.md)). |
| `heme export <model dir> <out.onnx>` | Export a GPT-2 model: `input_ids [1, context]` to logits. |
| `heme version`, `heme help` | |

Exit status: 0 success, 1 failure, 2 wrong usage.

## Training details

- The tokenizer (byte-level BPE, up to 768 tokens) is learned from the first
  200 kB of the text and saved with the model.
- The last tenth of the tokens is held out, and its loss is printed at the end.
- The model is saved every 200 steps and at the end.
- Resuming keeps the weights and tokenizer. The optimizer state and the step
  count of the learning-rate schedule start over; `heme finetune` keeps them
  ([training.md](training.md)).

## Generation options

| Option | Effect |
|---|---|
| `--int8` | Hold weights as int8: about a quarter of the memory and faster, slightly less exact. |
| `--temperature T` | 0 picks the most likely token every time. |
| `--top-k N`, `--top-p P`, `--min-p P` | Limit which tokens can be drawn. |
| `--repeat-penalty R` | Above 1.0, discourages repeats. |
| `--seed N` | Same seed, same text (default 11). |
| `--lora DIR` | Add a PEFT LoRA adapter to the model as it loads. |
| `--speculate` | Speculative decoding by prompt lookup, see below. |
| `--json` | The generated text is a JSON object. |
| `--choice TEXT` | The generated text is one of the choices; repeat the option. |

Generation stops at the model's end-of-sequence token or its context length.

`--speculate` guesses the next tokens from earlier repeats in the text and
checks several in one pass. The output is unchanged; it helps when the text
repeats itself, and costs a little when it does not.

`--json` and `--choice` mask every token that would break the rule, see
[constrained output](serving.md#constrained-output). They do not combine with
each other or with `--speculate`.

## Server

`heme serve <model dir> [port] [--int8] [--lora DIR]`: see
[serving.md](serving.md).

## Converting

Output extensions: `.safetensors`, `.pt` / `.pth` / `.bin`, `.gguf`, `.npz`.
Everything is written as F32. A `.gguf` written this way keeps Hugging Face tensor
names, so llama.cpp will not load it.
