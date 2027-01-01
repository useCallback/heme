# Library guide

Add the package:

```sh
blood pkg add github:useCallback/heme@v0.1.0 --path heme --caps Scheduler,Fs
```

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

`mut` and `move` are written at call sites: `model.params.load_from(w, "")?`,
`optimizer.step(mut params, grads)`. Values are not copied silently; use `.dup()`.

## Tensors

`heme.Tensor { shape, data }`, row-major f32.

- Make: `zeros`, `ones`, `full`, `scalar`, `from_vec`, `arange`, `randn`
- Shape: `reshape`, `permute`, `t`, `narrow`, `index_select`, `heme.concat`
- Elementwise: `add`, `sub`, `mul`, `div`, `zip`, `map`, `scale` (NumPy broadcasting)
- Reduce: `sum`, `mean`, `sum_axis`, `mean_axis`, `argmax`, `softmax`, `log_softmax`
- Linear algebra: `matmul`, `conv2d`, `pool2d`, `unfold`, `fold`

## Autograd

A `Graph` records operations; `Var` names a node. Build a new graph every step.

```blood
let g = heme.Graph.new()
let x = g.param(tensor)          // gets a gradient; `g.input` does not
let y = g.tanh(x)
let loss = g.sum(y)
g.backward(loss)
let gradient = g.grad(x)
```

Operations: `add sub mul div zip`, `map relu gelu gelu_tanh tanh sigmoid silu
exp ln`, `scale`, `matmul`, `reshape permute narrow concat gather`, `sum mean`,
`softmax log_softmax nll cross_entropy`, `layer_norm rms_norm causal_mask`,
`conv1d conv2d pool1d pool2d`, `batch_norm dropout softplus`, and the losses
`mse bce_with_logits huber` (mean reduction, as PyTorch computes them).

## Building models

Layers keep indices into a `Params`, so a model is a struct of layers plus one
`forward` function. Names and layouts are PyTorch's, so a saved `state_dict`
loads with `params.load_from(weights, "")?`.

| Layer | Like | Input |
|---|---|---|
| `DenseLayer` | `nn.Linear` (`Linear` is GPT-2's transposed form) | `[.., in]` |
| `Mlp` | linear layers with an activation between | `[.., in]` |
| `Conv1d`, `Conv2d` | `nn.Conv1d`, `nn.Conv2d` with groups | `[n, c, l]`, `[n, c, h, w]` |
| `BatchNorm` | `nn.BatchNorm1d` / `2d` | `[n, channels, ..]` |
| `Rnn`, `Gru`, `Lstm` | stacked, `batch_first`, one direction | `[batch, time, in]` |
| `TransformerEncoder` | `nn.TransformerEncoder`, pre- or post-norm, `padding_mask` | `[batch, time, width]` |

```blood
let params = heme.Params.new()
let rng = heme.Rng.new(1)
let lstm = heme.Lstm.new(mut params, "lstm", 4, 32, 2, mut rng)
let head = heme.DenseLayer.new(mut params, "head", 32, 3, heme.fan_in_std(32), mut rng)
// each step:
let vars = params.bind(mut g)
let states = lstm.forward(mut g, vars.view_of(), x)
let logits = head.forward(mut g, vars.view_of(), states.hidden[1])
let loss = g.cross_entropy(logits, targets.view_of())
```

Two things are explicit:

- **Training or evaluating.** `BatchNorm.forward` takes `train` and a second
  `Params` of buffers for its running statistics; no optimizer should see those,
  and they are saved separately. `g.dropout(x, p, mut rng)` is for training:
  do not call it when evaluating. The bundled models apply no dropout.
- **Initialisation** is a zero-mean normal and zero biases, not PyTorch's default.

`examples/train_models.blood` trains a CNN and an LSTM from scratch.

### BERT, ViT and a CNN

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
(no `config.json` is written). There is no WordPiece tokenizer yet, so BERT takes
token ids.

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

Also `Sgd`, `cosine_lr`, and the layers `Linear`, `LayerNorm`, `Attention`,
`Block`, `attend`.

## Language models

```blood
let model = heme.load_model("path/to/model")?          // heme.CausalLm
let tokenizer = heme.Tokenizer.load("path/to/model/tokenizer.json")?
let prompt = tokenizer.encode("Hello")
let rng = heme.Rng.new(1)
let out = model.generate(prompt.view_of(), 50, .{ temperature: 0.8, top_k: 40 }, mut rng)
let text = tokenizer.decode(out.view_of())
heme.save_model("copy", model)?
```

For training, match on the model and call `forward` with a graph:

```blood
match model {
    .Gpt2(gpt) => { let vars = gpt.params.bind(mut g); gpt.forward(mut g, vars.view_of(), ids, batch) }
    .Llama(llama) => {
        let vars = llama.params.bind(mut g)
        let cache = heme.KvCache.disabled()
        llama.forward(mut g, vars.view_of(), ids, batch, mut cache)
    }
}
```

`Gpt.new` and `Llama.new` make randomly initialised models.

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
let all = heme.frame.concat([df, more])?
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

## Muon

`Muon.new(params, lr)` is a drop-in for `AdamW` that often reaches a given loss
in fewer steps. Weight matrices get orthogonalised momentum; vectors and
embedding tables (`wte`, `wpe`, `embed` in the name) get AdamW.

```blood
let opt = heme.Muon.new(model.params, 0.002)
opt.step(mut model.params, grads.view_of())
```
