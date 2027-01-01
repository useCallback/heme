# Serving

```sh
heme serve <model dir> [port] [--int8]      # port 8080; --int8 goes last
```

The directory needs `config.json`, the weights and a `tokenizer.json`. `--int8`
holds weights as int8: less memory and faster, slightly less exact.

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
`usage`. Other fields, including `model` and `n`, are ignored. Generation ends at the model's end-of-sequence token, `max_tokens` or
the context length.

Chat needs a model whose template Heme
[recognises](formats.md#chat-templates); otherwise the server says `chat is off`
or answers 400. A model from `heme train` has none.

Up to 8 requests share each forward pass and the rest wait. A prompt reuses the
cache of the longest matching recent one. Requests are limited to 1 MiB.

It listens on 127.0.0.1 only and has no authentication or TLS. Put a reverse
proxy in front of it before exposing it.
