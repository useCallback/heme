# Command line

| Command | Does |
|---|---|
| `heme train <text file> <model dir> [steps]` | Train on a text file (default 500 steps). Resumes if the directory holds a model. |
| `heme finetune <model dir> <data> <out dir>` | Train an existing model further, all weights or LoRA adapters. Options in [training.md](training.md#command). |
| `heme merge <model dir> <adapter dir> <out dir>` | Add a PEFT LoRA adapter into its base model. |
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
  count of the learning-rate schedule start over; `heme finetune` keeps them
  ([training.md](training.md)).

## Generation options

| Option | Effect |
|---|---|
| `--int8` | Hold weights as int8: about a quarter of the memory and faster, slightly less exact. |
| `--temperature T` | 0 picks the most likely token every time. |
| `--top-k N`, `--top-p P`, `--min-p P` | Limit which tokens can be drawn. |
| `--repeat-penalty R` | Above 1.0, discourages repeats. |
| `--seed N` | Same seed, same text. |

Generation stops at the model's end-of-sequence token or its context length.

`--speculate` guesses the next tokens from earlier repeats in the text and
checks several in one pass. The output is unchanged; it helps when the text
repeats itself, and costs a little when it does not.

## Server

```sh
heme serve path/to/model 8080 --int8
curl http://127.0.0.1:8080/v1/completions \
  -d '{"prompt": "Once upon a time", "max_tokens": 64, "temperature": 0.8}'
```

`/v1/completions` and `/v1/chat/completions` (with `stream`), `/v1/models` and `/health` follow the OpenAI
shape. Up to 8 requests share each forward pass and the rest wait; a prompt
reuses the cache of the longest matching earlier one. Sampling fields:
`temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`, `seed`.

It listens on 127.0.0.1 only and has no authentication or TLS. Put a reverse
proxy in front of it before exposing it. Chat needs a model whose template Heme
recognises ([which ones](formats.md#chat-templates)).

## Converting

Output extensions: `.safetensors`, `.pt` / `.pth` / `.bin`, `.gguf`, `.npz`.
Everything is written as F32. A `.gguf` written this way keeps Hugging Face tensor
names, so llama.cpp will not load it.
