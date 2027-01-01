# Library guide

The public API by area. For a complete program, start with
[Build a custom model](custom-model.md); to browse a symbol, run
`blood show heme.<name>` in a project that depends on Heme.

[Blood](#blood-in-three-lines) · [Tensors](#tensors) ·
[Autograd](#autograd) · [Models](#bert-vit-and-a-cnn) ·
[Optimizers](#parameters-and-optimizers) · [Language models](#language-models) ·
[Generation](#fast-generation) · [Data](#data) · [ONNX](#onnx) · [GPU](#gpu)

Add the package:

```sh
blood pkg add github:useCallback/heme --branch main --path heme --caps Scheduler,Fs
```

`@v0.1.0` in place of `--branch main` gives the first release, which lacks much of
this page. The snippets below are fragments: they assume the `needs` and `fails`
of the function around them.

Blood gives a fetched package no host access unless you grant it: `Scheduler` is
for threads, `Fs` for loading and saving files. Leave one out if you do not use
that part.

Everything is under `heme`, with `heme.frame`, `heme.linalg` and `heme.onnx`
below it.

## Blood in three lines

Signatures say what a function needs and how it can fail:

- `needs { std.tasks.Tasks }`: it uses threads. Provide them once, in `main` or a
  test: `provide { std.tasks.PoolTasks } { ... }`.
- `needs { std.sys.Fs }`: it touches files.
- `fails { heme.FormatError }`: handle with `catch`, or pass on with `?`.

`mut` and `move` are written at call sites:
`optimizer.step(mut params, grads.view_of())`. Values are not copied silently; use `.dup()`.

## Tensors

`heme.Tensor { shape, data }`, row-major f32.

- Make: `zeros`, `ones`, `full`, `scalar`, `from_vec`, `arange`, `randn`
- Shape: `reshape`, `permute`, `t`, `narrow`, `index_select`, `heme.concat`
- Elementwise: `add`, `sub`, `mul`, `div`, `zip`, `map`, `scale` (NumPy broadcasting)
- Reduce: `sum`, `mean`, `sum_axis`, `mean_axis`, `argmax`, `softmax`, `log_softmax`
- Linear algebra: `matmul`, `conv2d`, `pool2d`, `unfold`, `fold`

```blood
let rng = heme.Rng.new(1)
let a = heme.Tensor.randn([2, 3], 1.0, mut rng)
let b = heme.Tensor.ones([3, 4])
let c = a.matmul(b)                        // [2, 4]; needs std.tasks.Tasks
let shifted = c.add(heme.Tensor.scalar(1.0))
let probabilities = shifted.softmax()      // along the last axis
```

## Autograd

A `Graph` records operations; `Var` names a node. In a training loop keep one
graph and call `g.reset()` at the start of each step.

```blood
let g = heme.Graph.new()
let x = g.param(heme.Tensor.ones([2, 3]))    // gets a gradient; `g.input` does not
let y = g.tanh(x)
let loss = g.sum(y)
g.backward(loss)
let gradient = g.grad(x)
```

Operations: `add sub mul div zip`, `map relu gelu gelu_tanh tanh sigmoid silu
exp ln`, `scale`, `matmul`, `reshape permute narrow concat gather`, `sum mean`,
`softmax log_softmax nll cross_entropy`, `layer_norm rms_norm causal_mask`,
`conv1d conv2d pool1d pool2d`, `batch_norm dropout softplus`, and the losses
`mse bce_with_logits huber` (mean reduction, as PyTorch computes them). Many of them use threads and need
`std.tasks.Tasks`.

## Building models

See [Build a custom model](custom-model.md).

## BERT, ViT and a CNN

```blood
let bert = heme.load_bert("path/to/bert")?     // config.json + safetensors
let out = bert.forward(mut g, vars.view_of(), tokens, [], [], batch)
// out.hidden, out.pooled, out.logits (with a sequence classifier)

let vit = heme.load_vit("path/to/vit")?
let logits = vit.forward(mut g, vars.view_of(), images).logits

let cnn = heme.Cnn.new(.{ height: 28, width: 28, classes: 10 }, 1)
let logits = cnn.forward(mut g, vars.view_of(), images, true)
```

`vars` comes from the model's `params`. `Bert.new` and `Vit.new` make random
models to train. Weights are saved with `heme.save_safetensors(path, model.params)`
(no `config.json` is written). `forward` takes token ids; `Tokenizer` reads BERT's
WordPiece `tokenizer.json`. `[]` for `types` and `keep` means one segment and no
padding.

## Parameters and optimizers

`Params` holds named tensors. `add` returns an index; `bind` puts all of them in a
graph as trainable variables (`freeze` as constants), indexed the same way.

```blood
let params = heme.Params.new()
let w = params.add("w", heme.Tensor.zeros([4, 1]))
let optimizer = heme.AdamW.new(params, 0.001)
// each step:
let vars = params.bind(mut g)
// ... use vars[w] ...
let gradients = g.grads_of(vars.view_of())
let _norm = heme.clip_grad_norm(mut gradients, 1.0)
optimizer.step(mut params, gradients.view_of())
```

Also `Sgd`, `cosine_lr`, and `Muon`, which follows `torch.optim.Muon`: weight
matrices get orthogonalised momentum; vectors and embedding tables (`wte`, `wpe`,
`embed` in the name) get AdamW.

```blood
let opt = heme.Muon.new(model.params, 0.002)
opt.step(mut model.params, grads.view_of())
```

Fine-tuning and LoRA have their own [page](training.md#library).

## Language models

```blood
let model = heme.load_model("path/to/model")?          // heme.CausalLm
let tokenizer = heme.Tokenizer.load("path/to/model/tokenizer.json")?
let prompt = tokenizer.encode("Hello")
let rng = heme.Rng.new(1)
let out = model.generate(prompt.view_of(), 50, .{ temperature: 0.8, top_k: 40 }, mut rng)
let text = tokenizer.decode_text(out.view_of())   // decode keeps special tokens
heme.save_model("copy", model)?
```

For training, match on the model and call `forward` with a graph:

```blood
let logits = match model {
    .Gpt2(gpt) => { let vars = gpt.params.bind(mut g); gpt.forward(mut g, vars.view_of(), ids, batch) }
    .Llama(llama) => {
        let vars = llama.params.bind(mut g)
        let cache = heme.KvCache.disabled()
        llama.forward(mut g, vars.view_of(), ids, batch, mut cache)
    }
}
```

`Gpt.new` and `Llama.new` make randomly initialised models.

For chat, render the conversation with the model's template and encode it with
`encode_raw` ([which templates](formats.md#chat-templates)):

```blood
let template = heme.ChatTemplate.from_config(config_text)?   // tokenizer_config.json
let messages: Vec<heme.ChatMessage> = [heme.ChatMessage { role: "user", content: "Hi" }]
let ids = tokenizer.encode_raw(template.render(messages.view_of(), true)?)
```

## Fast generation

`Engine` compiles a model for inference. It takes the weights, so memory is not
doubled, and runs without the autograd graph.

```blood
let engine = heme.Engine.new(heme.load_model("model")?)
engine.quantize()                       // optional: int8 weights

let session = heme.Session.new(ids.view_of())
let stop = heme.load_stop_tokens("model")?
let _ = engine.generate(mut session, 100, .{ temperature: 0.8, top_p: 0.9 }, stop.view_of(), mut rng)

// Many prompts in shared forward passes (continuous batching):
let done = engine.generate_batch(prompts.view_of(), 100, 8, .{}, stop.view_of(), mut rng)
```

`engine.generate_speculative`, with the same arguments as `generate`, guesses
tokens from earlier repeats in the text and checks several per pass.

A `Session` keeps its keys and values: push more tokens and only those are
computed. `fork` branches it, `truncate` rewinds it to reuse a prefix.

## Data

```blood
let df = heme.frame.read_csv("sales.csv")?
let totals = df.group_by("city", ["units"], [.Sum])?
let ordered = totals.sort_values("units", false)?
let features = df.to_tensor(["units", "price"])?
```

Time series and reshaping:

```blood
df.to_datetime("when")?                       // text to timestamps
let daily = df.resample("when", .Day { n: 1 }, ["units"], [.Sum])?
let smooth = df.rolling("price", 7, .Mean, 7)?
let wide = df.pivot_table("city", "kind", "units", .Sum)?
let all = heme.frame.concat([df.head(df.rows()), more])?   // concat takes its frames
df.fillna("price", 0.0)?
let complete = df.dropna([])?
let summary = df.describe_all()?
```

Also `pivot`, `ffill`, `bfill`, `fill_text`, `shift`, `diff`, `pct_change`,
`date_part`, `rename`, `drop_columns`. Timestamps have no time zone (offsets are
converted to UTC).

`heme.linalg`: `solve`, `inv`, `det`, `cholesky`, `eigh`, `eigvals`, `svd`, `qr`,
`pinv`, `lstsq`, `matrix_rank`, `cond`, `norm`, `fft`, `quantile`, `sort`,
`variance`. Singular values and ranks are cut off at f32 precision.

Statistics on tensors: `min`, `max`, `prod`, `var`, `std`, `median`,
`reduce_axis`, `argmin`, `argsort`, `unique`, `histogram`, `cumsum`, `cumprod`,
`diff`, `clip`, and `heme.cov`, `heme.corrcoef`.

Linear algebra takes the same tensors and fails with `heme.linalg.LinalgError`:

```blood
let a = heme.Tensor.from_vec([2, 2], [4.0f32, 1.0, 1.0, 3.0].to_vec())
let b = heme.Tensor.from_vec([2, 1], [1.0f32, 2.0].to_vec())
let x = heme.linalg.solve(a, b)?
let (values, vectors) = heme.linalg.eigh(a)?
```

## ONNX

```blood
let model = heme.onnx.load("model.onnx")?
let out = model.run([heme.onnx.Value.from_floats(input)])?
```

`heme.onnx.export` writes any autograd graph; `export_gpt` wraps a GPT-2.

## GPU

The separate `heme_gpu` package (Windows) offers `OpenCl.open()?.matmul(a, b)?`
and the same for `Cuda`. A package using it needs `allow_ffi: true` on the
dependency. See [`gpu-check/`](../gpu-check).
