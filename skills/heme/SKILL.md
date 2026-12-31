---
name: heme
description: Use the Heme machine learning library or `heme` command (Blood language). Use when training or running a language model in Blood, converting model files (safetensors, .pt, GGUF, npz, ONNX), tokenizing, or doing tensor, autograd, DataFrame or linear algebra work with Heme.
---

# Using Heme

## Command

```sh
heme train text.txt model-dir 500     # resumes if model-dir holds a model
heme generate model-dir "prompt" 100  # GPT-2, LLaMA, Mistral, Qwen2
heme info <file|dir>
heme convert <file|dir> out.safetensors   # or .pt .gguf .npz
heme export model-dir out.onnx            # GPT-2 only
```

## Library

```sh
blood pkg add github:useCallback/heme@v0.1.0 --path heme --caps Scheduler,Fs
```

Blood gives a fetched package no host access unless you grant it: `Scheduler` is
for threads, `Fs` for loading and saving files. Leave one out if you do not use
that part.

Fit a model (complete program):

```blood
namespace app

fn run() needs { std.tasks.Tasks, std.sys.Stdio } fails { std.sys.IoError } {
    let params = heme.Params.new()
    let w = params.add("w", heme.Tensor.zeros([1, 1]))
    let optimizer = heme.Sgd.new(params, 0.05, 0.9)
    for _step in 0..200u64 {
        let g = heme.Graph.new()
        let vars = params.bind(mut g)
        let x = g.input(heme.Tensor.from_vec([2, 1], [1.0f32, 2.0].to_vec()))
        let y = g.input(heme.Tensor.from_vec([2, 1], [2.0f32, 4.0].to_vec()))
        let predicted = g.matmul(x, vars[w])
        let difference = g.sub(predicted, y)
        let squared = g.mul(difference, difference)
        let loss = g.mean(squared)
        g.backward(loss)
        let gradients = g.grads_of(vars.view_of())
        optimizer.step(mut params, gradients.view_of())
    }
    let slope = params.tensors[w].data[0]
    std.sys.Stdio.write_out("slope $slope\n")?
}

pub fn main() needs { std.sys.Stdio } fails { std.sys.IoError } {
    provide { std.tasks.PoolTasks } { run()? }
}
```

Full surface: `docs/library.md` in the repository, or `blood show heme.<name>`.

## Limits to tell the user about

- CPU training only; GPU does matrix multiply only; CUDA is untested.
- Slower than PyTorch.
- f32 only; a model needs about 4 bytes per parameter, more while generating.
- Tokenizers: see docs/formats.md for the families and chat templates verified;
  others are refused.
- LLaMA rotary scaling (Llama 3.1+) and sliding windows are refused.

Check `docs/roadmap.md` before promising a feature.
