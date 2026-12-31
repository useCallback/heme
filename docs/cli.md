# Command line

| Command | Does |
|---|---|
| `heme train <text file> <model dir> [steps]` | Train on a text file (default 500 steps). Resumes if the directory holds a model. |
| `heme generate <model dir> <prompt> [tokens]` | Continue a prompt (default 100 tokens; temperature 0.8, top-k 40). Options below. |
| `heme info <file or model dir>` | List tensor names, shapes and the parameter count. |
| `heme convert <file or model dir> <out>` | Rewrite weights in the format of `<out>`'s extension. |
| `heme export <model dir> <out.onnx>` | Export a GPT-2 model: `input_ids [1, context]` to logits. |
| `heme version`, `heme help` | |

Exit status: 0 success, 1 failure, 2 wrong usage.

## Training details

- The tokenizer (byte-level BPE, up to 768 tokens) is learned from the first
  200 kB of the text and saved with the model.
- The last tenth of the tokens is held out, and its loss is printed at the end.
- The model is saved every 200 steps and at the end.
- Resuming keeps the weights and tokenizer. The optimizer state and the step
  count of the learning-rate schedule start over.

## Generation options

| Option | Effect |
|---|---|
| `--int8` | Hold weights as int8: about a quarter of the memory and faster, slightly less exact. |
| `--temperature T` | 0 picks the most likely token every time. |
| `--top-k N`, `--top-p P`, `--min-p P` | Limit which tokens can be drawn. |
| `--repeat-penalty R` | Above 1.0, discourages repeats. |
| `--seed N` | Same seed, same text. |

Generation stops at the model's end-of-sequence token or its context length.

## Converting

Output extensions: `.safetensors`, `.pt` / `.pth` / `.bin`, `.gguf`, `.npz`.
Everything is written as F32. A `.gguf` written this way keeps Hugging Face tensor
names, so llama.cpp will not load it.
