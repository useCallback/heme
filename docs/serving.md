# Serving

`heme serve` exposes one model through the parts of the OpenAI API that most
clients use: completions and chat, with streaming. Requests that are in flight
share each forward pass (continuous batching).

```sh
heme serve <model dir> [port] [--int8] [--lora DIR]      # port 8080
```

The directory needs `config.json`, the weights and a `tokenizer.json`. `--int8`
holds weights as int8: less memory and faster, slightly less exact. `--lora`
adds a PEFT LoRA adapter, such as one from `heme finetune`, to the model as it
loads.

```sh
curl http://127.0.0.1:8080/v1/completions \
  -d '{"prompt": "Once upon a time", "max_tokens": 64, "temperature": 0.8}'

curl http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

Point an OpenAI client at `http://127.0.0.1:8080/v1`; any API key is ignored. It
has not been tested against the OpenAI client libraries.

| Path | |
|---|---|
| `POST /v1/completions` | `prompt` must be a string |
| `POST /v1/chat/completions` | `messages` with `role` and string `content` |
| `GET /v1/models` | the one model being served |
| `GET /health` | `{"status":"ok"}` |

| Field | Default |
|---|---|
| `max_tokens` | 16; 256 for chat |
| `temperature` | 1.0 |
| `top_k`, `top_p`, `min_p`, `repetition_penalty` | off |
| `seed` | different for each request |
| `stream` | false; true sends server-sent events |

`stop` takes one string or up to four. Responses that are not streamed carry
`usage`. Other fields, including `model` and `n`, are ignored. Generation ends
at the model's end-of-sequence token, `max_tokens` or the context length.

## Constrained output

The server can force the shape of an answer, for both endpoints, streamed or
not:

| Field | The answer is |
|---|---|
| `"response_format": {"type": "json_object"}` | one JSON object |
| `"guided_choice": ["yes", "no"]` | exactly one of the strings (vLLM's name), up to 256 of them |

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "A person as JSON"}],
       "response_format": {"type": "json_object"}, "max_tokens": 200}'
```

Tokens that would break the rule are masked before sampling, so any sampling
settings work. Ask for JSON in the prompt as well: the rule fixes the syntax,
not the content. `finish_reason: "length"` means the object may be cut off.
Nesting is limited to 64 levels and whitespace to 8 characters in a row. JSON
schemas and grammars are not supported yet.

## Responses

A non-streamed completion looks like this; chat puts
`"message": {"role": "assistant", "content": "..."}` in place of `text`:

```json
{"id": "cmpl-1", "object": "text_completion", "model": "my-model",
 "choices": [{"index": 0, "text": " there was", "finish_reason": "length"}],
 "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}}
```

`finish_reason` is `stop` (end-of-sequence token or a `stop` string) or
`length`. A streamed response is a series of `data:` events ending in
`data: [DONE]`. Errors are `{"error": {"message": ..., "type":
"invalid_request_error"}}` with status 400, 404, 405, 413, 431 or 501.

## Chat and limits

Chat needs a model whose template Heme
[recognises](formats.md#chat-templates); otherwise the server says `chat is off`
or answers 400. A model from `heme train` has none.

| Limit | |
|---|---|
| Requests generating at once | 8; the rest wait |
| Open connections | 64 |
| Request size | 1 MiB, headers 16 KiB |
| Time to send a whole request | 30 s |
| Finished sessions kept for prefix reuse | 4 |

A prompt reuses the cache of the kept session that shares its longest prefix, so
a long system prompt or a growing conversation is computed once. Each response
closes its connection, and chunked request bodies are not accepted.

It listens on 127.0.0.1 only and has no authentication or TLS. Put a reverse
proxy in front of it before exposing it.

What the server does not do yet (`n`, `logprobs`, tool calls, JSON
schemas, metrics, GPUs) is in the [roadmap](roadmap.md#compared-with-vllm).
