# Examples

Run from the repository root with `blood run heme_examples.<name>.main`. None
needs a download or Python.

| Name | Shows | File |
|---|---|---|
| `autograd` | fit a line with autograd and SGD | [autograd.blood](autograd.blood) |
| `custom_model` | define a model, train, save and load weights | [custom_model.blood](custom_model.blood) |
| `models` | train the built-in CNN and LSTM | [train_models.blood](train_models.blood) |
| `char_gpt` | train a character-level GPT | [char_gpt.blood](char_gpt.blood) |
| `sampling` | tokenizer, inference engine, sampling settings | [sampling.blood](sampling.blood) |
| `lora` | fine-tune with LoRA, save a PEFT adapter, merge | [lora.blood](lora.blood) |
| `rl` | PPO on the cart-pole | [rl.blood](rl.blood) |
| `rl_pendulum` | SAC on the pendulum, with continuous actions | [rl_pendulum.blood](rl_pendulum.blood) |
| `rl_distributed` | actor-learner training on threads or over TCP | [rl_distributed.blood](rl_distributed.blood) |
| `selfplay` | AlphaZero on Tic-tac-toe and Connect Four | [selfplay.blood](selfplay.blood) |
| `llm_rl` | DPO and GRPO on a tiny language model | [llm_rl.blood](llm_rl.blood) |
| `dataframe` | CSV, group-by, sort, to tensor | [dataframe.blood](dataframe.blood) |

Files that an example writes go to `build/`. A new example is a file here with
its own `namespace heme_examples.<name>` and `main`; add it to this table, to
`scripts/check.sh`, `scripts/check.ps1` and to `.github/workflows/ci.yml`.
