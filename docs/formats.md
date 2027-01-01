# Model and file formats

What Heme reads and writes, and what it refuses. A file that uses something not
listed here gets an error with a message, never an approximation.

```sh
heme info model.safetensors        # what is inside
heme convert model.pt model.gguf   # the extension picks the output format
```

| Format | Read | Write | Notes |
|---|---|---|---|
| safetensors | yes, sharded too | yes | F32 written |
| PyTorch `.pt` / `.bin` | yes | yes | zip format (PyTorch 1.6+); nested dicts become `outer.inner` |
| GGUF | F32, F16, BF16, I8, I32, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K to Q6_K | F32 | IQ and ternary types not supported |
| npy / npz | yes | yes | Fortran order and deflate supported |
| ONNX | run | export | see below |

All dtypes are converted to f32 in memory, so a BF16 checkpoint takes twice its
file size.

## Model directories

`config.json` plus `model.safetensors` or a sharded index.

| `model_type` | Notes |
|---|---|
| `gpt2` | |
| `llama` | no `attention_bias` / `mlp_bias`; no rotary scaling (so not Llama 3.1+) |
| `mistral` | no sliding window |
| `qwen2` | no sliding window |

Anything unsupported is refused with a message rather than loaded approximately.

## llama.cpp GGUF models

`heme.load_model("model.gguf")` (or `parse_gguf_model`) loads a file whose
`general.architecture` is `llama` or `qwen2`: the configuration comes from the
metadata, tensor names become Hugging Face's, and for `llama` the query and key
rows are put back in Hugging Face's order. Weights are dequantized to f32. The
tokenizer stored in the file is not read, so `heme generate` still needs a model
directory. Rotary scaling, sliding windows and `llama` biases are refused.
`load_weights` returns the tensors under llama.cpp's own names.

## Tokenizers

`Tokenizer.load` reads a Hugging Face `tokenizer.json`.

| Part | Supported |
|---|---|
| model | BPE (including byte fallback), WordPiece, Unigram |
| normalizer | Sequence, NFC, NFD, Lowercase, StripAccents, BertNormalizer, Prepend, Replace (plain string), Precompiled (SentencePiece) |
| pre_tokenizer | Sequence, ByteLevel, Digits, BertPreTokenizer, WhitespaceSplit, Metaspace, Split (only the Llama 3 and Qwen2 patterns) |
| post_processor | Sequence, TemplateProcessing, BertProcessing, RobertaProcessing, ByteLevel |
| decoder | Sequence, ByteLevel, WordPiece, Metaspace, Replace, ByteFallback, Fuse, Strip |
| added tokens | with `lstrip`, `rstrip`, `normalized` and `special` |

Anything else is refused, as are `single_word` added tokens, truncation and
padding settings, BPE dropout, and WordPiece or Unigram tokens over 1024 bytes.
Such a model still loads and runs on token ids.

`encode` adds the ids of the post-processor (`<s>`, `[CLS]`, ...), as Hugging
Face does; `encode_raw` does not. `decode` keeps special tokens, `decode_text`
leaves them out. `to_json` gives back the file a tokenizer was read from.

`tools/tokenizer_check.py` compares ids and decoded text with `tokenizers`
for SmolLM2-135M (base and Instruct), Qwen2-0.5B-Instruct, Llama 3 8B Instruct,
bert-base-uncased and -cased, t5-small, TinyLlama 1.1B Chat (the LLaMA 2
tokenizer) and Mistral 7B Instruct v0.3.

### Chat templates

`ChatTemplate.from_config` takes the text of `tokenizer_config.json`, and
`render` gives the prompt, to be encoded with `encode_raw`. Jinja is not
interpreted. These templates are recognised by their exact text: plain ChatML,
SmolLM2, Qwen2, Llama 3 Instruct, Mistral 7B (`[INST]`) and Mistral 7B
Instruct v0.3 (without tool calls). Any other is refused, as is a template kept
in a separate `chat_template.jinja`.

## ONNX operators

Add Sub Mul Div Pow Max Min Equal Less Neg Abs Exp Log Sqrt Relu Tanh Sigmoid
Erf Gelu Clip Identity Dropout Cast MatMul Gemm Softmax LogSoftmax Reshape
Flatten Transpose Unsqueeze Squeeze Concat Gather Slice Split Shape Constant
ConstantOfShape Range Expand Where ReduceMean ReduceSum LayerNormalization Conv
MaxPool AveragePool GlobalAveragePool BatchNormalization.

Not supported: external weight files, dilated convolutions, `auto_pad` SAME,
uneven padding.

## Limits

To bound what a crafted file can cost: tensors may not share bytes in
safetensors, GGUF or zip archives; npy rank is at most 64; an ONNX tensor
computed while running a graph is at most 2^28 elements; pickle names are at
most 256 bytes. A large language model exported to ONNX with long sequences can
exceed the ONNX limit.

## Safety

Model files are untrusted input. Pickle data is interpreted by a small machine
that knows only how to build tensors; it cannot call anything. Sizes, shapes and
offsets are bounds-checked, and the tests truncate and corrupt files of every
format. This is testing, not an audit: see [SECURITY.md](../SECURITY.md).
