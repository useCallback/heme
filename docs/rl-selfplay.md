# Self-play and language-model reinforcement learning

Two-player games with tree search and self-play (`heme/rl/selfplay`), and
preference and reward training for Heme's causal language models
(`heme/rl/llm`). Everything runs on the CPU and needs `std.tasks.Tasks`.

```sh
blood run heme_examples.selfplay.main   # AlphaZero on tic-tac-toe and Connect Four
blood run heme_examples.llm_rl.main     # DPO, a reward model and GRPO
```

## Games

A game implements `heme.BoardGame`: `dup`, `action_count`, `feature_count`,
`legal`, `play`, `status` and `features`. The position is always seen from the
side to move, and `status` is `Ongoing`, `Lost` (for the side to move) or
`Drawn`. `heme.TicTacToe` and `heme.ConnectFour` are included. Generic functions
also ask for `std.Storable`: a position must own its data.

## Search and self-play

- `search_with_rollouts` is plain Monte Carlo tree search; `search_with_net` is
  AlphaZero's PUCT search with an `AzNet` (an MLP with policy and value heads).
- `AlphaZero.train_iteration` plays `games` games in parallel, `league_games` of
  them against past networks, then trains on a replay buffer. The same seeds give
  the same weights.
- `play_series` matches two `Agent`s: `Random`, `Rollout(simulations)` or
  `Network(net, simulations)`; 0 simulations plays the policy without search.
- `League` keeps opponents with Elo ratings and picks the ones the learner beats
  least more often.

```blood
fn learn() needs { std.tasks.Tasks } {
    let start = heme.ConnectFour.new()
    let trainer = heme.AlphaZero.new(heme.AzNet.for_game(start, [128, 128], 1),
        .{ simulations: 48, games: 16, league_games: 4 }, 7)
    trainer.snapshot(0)
    for i in 0..20u64 {
        let _ = trainer.train_iteration(start)
        if i % 5 == 4 { trainer.snapshot(0) }
    }
    let _ = heme.play_series(start, .Network(trainer.net.dup(), 100), .Rollout(500), 20, 3)
}
```

### Evolution strategies

`evolution_ask` returns antithetic perturbations of a `Params`; score them in any
way, then `evolution_update` moves the weights using the ranks of the scores.

## Language models

`LmPolicy.full(model)` trains every weight of a `CausalLm`;
`LmPolicy.adapters(model, lora_config, seed)` trains LoRA adapters only.
`policy.snapshot()` returns the model with adapters merged, and `Lora.save`
writes the adapters as usual.

| Need | Use |
|---|---|
| Preference pairs | `parse_preferences`, `load_preferences`: lines of `{"prompt", "chosen", "rejected"}` |
| Prompts | `parse_tasks`: lines of `{"prompt", "answer"?}` |
| DPO | `DpoTrainer` |
| Rule rewards | the `Reward` trait; `TokenShare`, `ExactAnswer` are included |
| Learned reward | `RewardModel`, trained on the same pairs |
| GRPO | `GrpoTrainer.train_step` with a `Reward`, or `sample` then `update` with any scores |

Bad files give a `FormatError` naming the line; a pair longer than the context is
refused rather than cut. Bad token ids, lengths or rewards give a `ModelError`.

```blood
fn tune(move model: heme.CausalLm, tokenizer: heme.Tokenizer, lines: str) -> heme.CausalLm
    needs { std.tasks.Tasks } fails { heme.FormatError, heme.ModelError } {
    let pairs = heme.parse_preferences(lines, tokenizer, model.context(), .None)?
    let policy = heme.LmPolicy.adapters(move model, .{ rank: 8, alpha: 16.0, targets: ["q_proj", "v_proj"] }, 0)?
    let trainer = heme.DpoTrainer.new(move policy, .{ beta: 0.1, lr: 0.0001 })
    for _step in 0..100u64 { let _ = trainer.train_step(pairs.view_of())? }
    trainer.policy.snapshot()
}
```

The GRPO loss follows TRL's `GRPOTrainer`: per-group advantages with the sample
standard deviation, a clipped ratio and a per-token KL penalty. The reward
model's score is a learned linear function of the logits at the last token.

## Checks

`heme/rl/llm/reference.py` (PyTorch) prints the reference values that the tests
use for the AlphaZero, DPO, preference and GRPO losses, their gradients, the
group advantages and Elo.

## Limits

- No batched inference in tree search: each leaf is one forward pass. Networks
  are MLPs; there is no convolutional tower or symmetry augmentation.
- Training state of `AlphaZero`, the LLM trainers and the league is not saved to
  checkpoints; only their weights can be.
- Sequence log probabilities build a `[tokens, vocabulary]` table, so large
  vocabularies need small batches. There is no gradient accumulation.
- Only GPT-2 and LLaMA-family models, as elsewhere in Heme. The LLM trainers have
  been run on tiny random models, not on pretrained ones.
