# Build a custom model

A model is a struct holding a `Params` and some layers, plus a `forward`
function. Add the package as in the [library guide](library.md), then put this in
`main.blood` of a package named `app` and run `blood run app.main`. It trains an
LSTM to say whether a sequence of numbers sums to more than zero, saves the
weights and loads them back.

```blood
namespace app

/// A small classifier: an LSTM over a sequence, then a linear layer.
struct Classifier {
    params: heme.Params
    lstm: heme.Lstm
    head: heme.DenseLayer
}

fn Classifier.new(seed: u64) -> Classifier {
    let params = heme.Params.new()
    let rng = heme.Rng.new(seed)
    let lstm = heme.Lstm.new(mut params, "lstm", 1, 16, 1, mut rng)
    let head = heme.DenseLayer.new(mut params, "head", 16, 2, heme.fan_in_std(16), mut rng)
    Classifier { params, lstm, head }
}

/// Logits `[batch, 2]` for `[batch, time, 1]` inputs.
fn Classifier.forward(m: Classifier, mut g: heme.Graph, vars: [heme.Var], x: heme.Var) -> heme.Var
    needs { std.tasks.Tasks } {
    let states = m.lstm.forward(mut g, vars, x)
    m.head.forward(mut g, vars, states.hidden[0])
}

/// Is the sum of each sequence positive?
fn batch(size: u64, time: u64, mut rng: heme.Rng) -> (heme.Tensor, Vec<u64>) {
    let inputs = heme.Tensor.zeros([size, time, 1])
    let labels: Vec<u64> = []
    for b in 0..size {
        let sum: f32 = 0.0
        for t in 0..time {
            let value = rng.uniform() - 0.5
            inputs.data[b * time + t] = value
            sum += value
        }
        labels.push(if sum > 0.0 { 1 } else { 0 })
    }
    (inputs, labels)
}

fn train() needs { std.tasks.Tasks, std.sys.Stdio, std.sys.Fs } fails { std.sys.IoError, heme.FormatError } {
    let model = Classifier.new(1)
    let optimizer = heme.AdamW.new(model.params, 0.02)
    let rng = heme.Rng.new(2)
    let g = heme.Graph.new()
    for step in 0..100u64 {
        let (inputs, labels) = batch(32, 8, mut rng)
        g.reset()
        let vars = model.params.bind(mut g)
        let x = g.input(inputs)
        let logits = model.forward(mut g, vars.view_of(), x)
        let loss = g.cross_entropy(logits, labels.view_of())
        g.backward(loss)
        let grads = g.grads_of(vars.view_of())
        let _norm = heme.clip_grad_norm(mut grads, 1.0)
        optimizer.step(mut model.params, grads.view_of())
        if step % 20 == 0 {
            let value = g.value(loss).item()
            std.sys.Stdio.write_out("step $step loss $value\n")?
        }
    }
    heme.save_safetensors("classifier.safetensors", model.params)?
    let weights = heme.load_weights("classifier.safetensors")?
    model.params.load_from(weights, "")?
}

pub fn main() needs { std.sys.Stdio, std.sys.Fs } fails { std.sys.IoError, heme.FormatError } {
    provide { std.tasks.PoolTasks } { train()? }
}
```

## How it fits together

1. `new` adds every weight to one `Params` and keeps the layers, which are only
   indices into it.
2. Each step, `params.bind` puts the weights into the graph as `vars`.
3. `forward` builds the computation from `vars` and the input.
4. `backward` fills the gradients, `grads_of` collects them in `Params` order,
   and the optimizer updates `params` in place.

A shape mistake shows up when the op runs, so try one forward pass on a tiny
batch first.

## Layers

Names and layouts are PyTorch's, so a `state_dict` saved as safetensors or `.pt`
loads with `load_weights` and `params.load_from`.

| Layer | Like | Input |
|---|---|---|
| `DenseLayer` | `nn.Linear` (`Linear` is GPT-2's transposed form) | `[.., in]` |
| `Mlp` | linear layers with an activation between | `[.., in]` |
| `Conv1d`, `Conv2d` | `nn.Conv1d`, `nn.Conv2d` with groups | `[n, c, l]`, `[n, c, h, w]` |
| `BatchNorm` | `nn.BatchNorm1d` / `2d` | `[n, channels, ..]` |
| `Rnn`, `Gru`, `Lstm` | stacked, `batch_first`, one direction | `[batch, time, in]` |
| `TransformerEncoder` | `nn.TransformerEncoder`, pre- or post-norm, `padding_mask` | `[batch, time, width]` |

Also `LayerNorm`, `Attention`, `Block` and `attend`. A layer holds indices into
`Params`, not tensors; `params.add(name, tensor)` makes your own weight, used as
`vars[index]`. The operations are listed in the
[library guide](library.md#autograd).

[`examples/train_models.blood`](../examples/train_models.blood) trains a CNN and
an LSTM. [`examples/custom_model.blood`](../examples/custom_model.blood) builds
a residual network from layers.

## Things to get right

- **Call `g.reset()` each step** and keep one `Graph`: it reuses the buffers. A
  `Var` from before the reset is no longer valid.
- **Evaluating.** Use `params.freeze` instead of `bind`, and skip `backward`.
- **Batch norm and dropout are explicit.** `BatchNorm.forward` takes `train` and
  a second `Params` of buffers for its running statistics; no optimizer should
  see those, and they are saved separately. `g.dropout(x, p, mut rng)` is for
  training only.
- **Initialisation** is a zero-mean normal and zero biases, not PyTorch's default.
- **Effects.** A function that runs most graph operations or layers declares
  `needs { std.tasks.Tasks }`; provide `std.tasks.PoolTasks` once, in `main`.
- **Saved files hold weights only**: build the same architecture, then load.
