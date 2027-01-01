---
name: heme
description: Use the Heme machine learning library or `heme` command (Blood language). Use when training, fine-tuning (LoRA), running or serving a language model with Heme, building a neural network in Blood, converting model files (safetensors, .pt, GGUF, npz, ONNX), or doing tokenizer, tensor, autograd, reinforcement learning, DataFrame or linear algebra work with Heme.
---

# Using Heme

Paths below are in the Heme repository (https://github.com/useCallback/heme).
Check `docs/roadmap.md` before promising a feature: only its "What exists today"
section describes working code. Website: https://usecallback.github.io/heme/

## Command

```sh
heme train text.txt model-dir 500        # resumes if model-dir holds a model
heme finetune model-dir data.jsonl out --lora 8 --merge   # without --lora: all weights
heme merge model-dir adapter-dir out     # adapter into its base model
heme generate model-dir "prompt" 100     # --int8 --lora DIR --speculate --json --choice yes --choice no
heme serve model-dir 8080 --int8         # OpenAI-style API on 127.0.0.1, no auth
heme info <file|dir>
heme convert <file|dir> out.safetensors  # or .pt .gguf .npz
heme export model-dir out.onnx           # GPT-2 only
```

Models are Hugging Face directories: GPT-2, LLaMA, Mistral, Qwen2. `generate` and
`serve` do not load LoRA adapters: merge first. Install with
`scripts/install.sh` or `scripts\install.ps1`.

## Library

```sh
blood pkg add github:useCallback/heme --branch main --path heme --caps Scheduler,Fs
```

`--caps` grants the fetched package threads (`Scheduler`) and files (`Fs`). `@v0.2.0` in place of `--branch main` pins a release.

Fit a model (complete program):

```blood
namespace app

fn run() needs { std.tasks.Tasks, std.sys.Stdio } fails { std.sys.IoError } {
    let params = heme.Params.new()
    let w = params.add("w", heme.Tensor.zeros([1, 1]))
    let optimizer = heme.Sgd.new(params, 0.05, 0.9)
    let g = heme.Graph.new()
    for _step in 0..200u64 {
        g.reset()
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

Blood is not Rust. Run `blood guide` and `blood guide traps` before writing it,
and `blood check` after.

- `mut` / `move` are written at call sites too; `.dup()` copies a tensor.
- No `as`, no imports: `.to_f32()`, `.to_u64()`, full paths for `std`.
- Handle failures with `?` or `catch`, and list them in `fails { .. }`.
- Most graph ops and layers need `std.tasks.Tasks`: declare it in `needs` and
  provide `std.tasks.PoolTasks` in `main`.
- In a loop, keep one `Graph` and call `g.reset()` per step.
- Some calls take ownership (`heme.frame.concat`, `Trainer.adapters`,
  `Engine.new`).
- `test`, `region` and `recur` are keywords.

Reinforcement learning (partial: discrete actions, CPU): `heme.Ppo`,
`heme.Dqn`, `heme.Reinforce` over the `heme.Environment` trait.

Where to look: `docs/custom-model.md` (layers, training), `docs/training.md`
(LoRA, RL), `docs/serving.md`, `docs/library.md`; or `blood show heme.<name>`.

## Limits to tell the user about

- CPU training only; GPU does matrix multiply only; CUDA has never run.
- Speed against PyTorch depends on the workload; do not promise it is faster.
- f32 in memory (int8 only for generation).
- Constrained output is JSON objects or fixed choices only: no schemas.
- No distributed data-parallel training of language models.
- Tokenizers and chat templates: only those in `docs/formats.md`; others are
  refused.
- LLaMA rotary scaling (Llama 3.1+) and sliding windows are refused.
