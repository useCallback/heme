# Training

Train a language model from scratch, fine-tune a whole one, or train small LoRA
adapters on top of it. Everything runs on the CPU in f32, so pick models and data
to match: the smaller GPT-2 and LLaMA-family models are the practical range.

| To | Use |
|---|---|
| Make a small model from a text file | [`heme train`](cli.md#training-details) |
| Change how an existing model behaves, cheaply | `heme finetune --lora` |
| Update every weight | `heme finetune` |
| Train a model of your own design | [custom models](custom-model.md) |
| Train an agent | [reinforcement learning](#reinforcement-learning) |

## LoRA in four steps

1. Get a model directory: a Hugging Face GPT-2, LLaMA, Mistral or Qwen2 one, or
   one made by `heme train`.
2. Write `data.jsonl`, one example per line:

   ```json
   {"prompt": "Q: What is Heme?\nA:", "completion": " A library."}
   ```

3. Train the adapter:
   `heme finetune my-model data.jsonl my-adapter --lora 8 --steps 200`
4. `generate` and `serve` do not load adapters, so merge first:
   `heme merge my-model my-adapter my-merged` (or pass `--merge` in step 3).

Leave out `--lora` to train every weight.

## Command

```sh
heme finetune <model dir> <data> <out dir>              # every weight
heme finetune <model dir> <data> <out dir> --lora 8     # LoRA adapters only
heme merge <model dir> <adapter dir> <out dir>          # adapter into the model
```

The model directory is a Hugging Face one (GPT-2, LLaMA, Mistral, Qwen2) with a
`tokenizer.json` that [Heme can read](formats.md#tokenizers).

Data ending in `.jsonl` holds one example per line, either `{"text": "..."}` or
`{"prompt": "...", "completion": "..."}`; only the completion is learned, and the
model's end-of-sequence token is appended. Any other file is read as one text and
cut into windows.

| Option | Default | |
|---|---|---|
| `--steps N` | 100 | optimizer updates |
| `--batch N` | 4 | sequences per micro-batch |
| `--accumulate N` | 1 | micro-batches per update |
| `--length N` | context, at most 256 | tokens per sequence; longer examples are cut at the end |
| `--lr X` | 0.00005, with LoRA 0.001 | |
| `--warmup N` | steps / 20 | |
| `--schedule S` | `linear` | `constant`, `linear`, `cosine`, `step` |
| `--optimizer O` | `adamw` | `adamw`, `sgd`, `rmsprop`, `adagrad` |
| `--weight-decay X` | 0.01 | |
| `--clip X` | 1.0 | gradient norm limit; 0 turns it off |
| `--seed N` | 0 | shuffling and adapter initialisation |
| `--save-every N` | 100 | updates between checkpoints |
| `--stop-after N` | | stop early and continue in a later run |
| `--lora R` | | adapter rank |
| `--alpha A` | R | adapter scale is A / R |
| `--targets a,b` | `c_attn` (GPT-2), `q_proj,v_proj` | module names to adapt |
| `--merge` | | also write the merged model to `<out dir>/merged` |

Without `--lora` the output is a model directory. With it, the output is
`adapter_config.json` and `adapter_model.safetensors`, which PEFT loads:

```python
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("model"), "out")
```

## Checkpoints

`<out dir>/checkpoint.safetensors` holds the trained weights, the optimizer state
and the step count, and is replaced atomically. Running the same command again
continues from it, and the result is bit for bit what one uninterrupted run on
the same machine and build gives. A run with other settings, data size or model
shape is refused. The fingerprint does not cover the data's contents or the
model's weights, so keep both unchanged. Delete the file to start over.

A full fine-tuning checkpoint is three times the size of the weights.

## Library

`Trainer.full` and `Trainer.adapters` take a loaded model and a `TrainConfig`;
`train_step` takes a `Dataset`; `into_model` returns the result with any adapters
merged. The pieces work on their own:

```blood
let model = heme.load_model("model")?
let tokenizer = heme.Tokenizer.load("model/tokenizer.json")?
let text = std.sys.decode_utf8_lossy(std.sys.Fs.read("data.jsonl")?)
let data = heme.Dataset.from_jsonl(text, tokenizer, 128, .None)?   // .Some(eos) to append it
let targets = heme.default_lora_targets(model)
let trainer = heme.Trainer.adapters(move model, heme.LoraConfig { rank: 8, alpha: 8.0, targets },
    heme.TrainConfig { steps: 100, lr: 0.001 })?
while trainer.step < 100 {
    let loss = trainer.train_step(data)
}
if trainer.lora is .Some(lora) { lora.save(trainer.weights, "adapter", "model")? }
heme.save_model("merged", trainer.into_model())?   // writes config.json and weights, not the tokenizer
```


| | |
|---|---|
| `Lora.inject`, `Lora.apply`, `Lora.merge`, `Lora.save`, `load_lora` | adapters |
| `Dataset.from_jsonl`, `from_tokens`, `batch_at`, `collate` | batches; batch `i` depends only on the seed and `i` |
| `Optimizer`, `Schedule`, `GradAccumulator` | the update |
| `encode_training_state`, `decode_training_state` | checkpoints for your own loop |

## Reinforcement learning

This part is young: discrete actions, vector observations, one environment at a
time, on the CPU. The [roadmap](roadmap.md#phase-4-the-full-reinforcement-learning-pipeline)
sets out the full pipeline it should become.

| | |
|---|---|
| `Environment` | the trait to implement for your own task |
| `CartPole`, `GridWorld` | built-in environments |
| `Reinforce.update` | policy gradient with a mean baseline |
| `Dqn.episode` | Q-learning with a replay buffer and target network |
| `Ppo.update` | clipped PPO with a critic and GAE |
| `greedy_episode` | play without exploring |

A task implements four methods: `observation_size`, `action_count`,
`reset(rng)` and `step(action)`, which returns a `Transition` with the next
state, the reward, and whether the episode was `terminated` (over for good) or
`truncated` (cut off). This trains PPO on the cart-pole:

```blood
let env = heme.CartPole.new()
let agent = heme.Ppo.new(4, 2, 1)          // observations, actions, seed
for update in 0..30u64 {
    let reward = agent.update(mut env)     // mean episode reward
    std.sys.Stdio.write_out("update $update mean reward $reward\n")?
}
let best = heme.greedy_episode(agent.policy, mut env, mut heme.Rng.new(9))
```

```sh
blood run heme_examples.rl.main
```

PPO on the cart-pole: the mean episode reward was 26 after the first update and
reached the maximum of 500 at the eleventh of 30, in about 6 seconds on the
development machine.

## Checked against PEFT and PyTorch

`tools/lora_check.py` (see [testing.md](testing.md)) builds tiny GPT-2 and LLaMA
models and compares logits: PEFT adapters applied and merged by Heme, Heme's
adapters loaded by PEFT, and five AdamW updates made by both, for adapters and
for all weights.

## Not supported

- DoRA, adapter biases, per-module ranks, adapters on the embedding or output
  layer, and adapter dropout (training runs without dropout). Rank-stabilised
  LoRA (`use_rslora`) is supported when loading and in `LoraConfig`.
- `heme generate` does not load adapters: merge first.
- Mixed precision and GPU training: everything trains in f32 on the CPU.
