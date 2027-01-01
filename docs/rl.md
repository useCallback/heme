# Reinforcement learning

Everything here is in `heme/rl/`, pure Blood on the CPU. Anything that runs a
network needs `std.tasks.Tasks`; provide `std.tasks.PoolTasks` in `main`.

## Environments

| Environment | Actions | Notes |
|---|---|---|
| `CartPole` | 2 | Gymnasium `CartPole-v1` |
| `MountainCar` | 3 | Gymnasium `MountainCar-v0` |
| `GridWorld` | 4 | walls, one goal |
| `ContextBandit` | any | fixed-length episodes |
| `Pendulum` | 1 real in `[-2, 2]` | Gymnasium `Pendulum-v1` |
| `MountainCarContinuous` | 1 real in `[-1, 1]` | Gymnasium `MountainCarContinuous-v0` |

The dynamics are checked against trajectories from Gymnasium 1.4.0 in
`heme/tests/rl_env_tests.blood`. Reset states come from Heme's own generator, so
they differ from Gymnasium's for the same seed.

Implement `Environment` (discrete) or `ContinuousEnvironment` to add your own.
`Bandit` with `BanditAgent` covers multi-armed bandits (epsilon-greedy, UCB1).

Wrappers for discrete environments: `Shaped` (potential-based shaping),
`TimeLimit`, `NormalizedObservation`.

`VecEnv` steps many copies of a discrete environment on threads. Results do not
depend on the thread count. Starting tasks costs time, so cheap environments such
as cart-pole gain nothing from threads.

## Algorithms

| Type | Method |
|---|---|
| `Reinforce`, `Ppo` | policy gradient; PPO with GAE |
| `A2c` | advantage actor-critic on `VecEnv` |
| `Dqn` | DQN; set `double`, `n_step`, call `prioritize()` |
| `Sac` | soft actor-critic (`Sac.new`) or TD3 (`Sac.td3`) |
| `Impala` | actor-learner with V-trace |

```blood
namespace rl_doc.control

fn pendulum() needs { std.tasks.Tasks } {
    let env = heme.Pendulum.new()
    let agent = heme.Sac.new(3, 1, 1)
    agent.reward_scale = 0.1
    for _episode in 0..12u64 { let _ = agent.episode(mut env) }
    let _ = agent.evaluate(mut env, mut heme.Rng.new(9))
}

fn vectorized() needs { std.tasks.Tasks } {
    let envs: Vec<heme.CartPole> = []
    for _i in 0..8u64 { envs.push(heme.CartPole.new()) }
    let copies = heme.VecEnv.new(move envs, 5)
    let agent = heme.A2c.new(4, 2, 1)
    for _update in 0..300u64 { let _ = agent.update(mut copies) }
}
```

## Imitation, offline data and learned rewards

`Trajectories` holds recorded steps with discrete or continuous actions.
`record` makes them from an expert, `save` and `load` use a safetensors file, and
loading refuses inconsistent or non-finite data. For a file from elsewhere, also
call `check_actions` before learning from it.

* `behaviour_clone` fits a network to the recorded actions.
* `Dagger` lets the learner play while the expert labels what it saw.
* `Gail` trains a discriminator whose logit replaces the environment's reward
  for a `Ppo` learner. Discrete actions only.
* `StepRewardModel` learns a reward from `Preference`s between segments.
  `simulated_preference` stands in for a person by comparing recorded rewards.
* Offline: `Dqn.load_data`, then `train_offline`, with `conservative > 0` for
  CQL. The penalty pulls action values towards the data's behaviour, so where
  true values differ by little, use a small weight (0.05 in the grid test).

```blood
namespace rl_doc.imitation

fn expert(state: [f32]) -> u64 { if state[2] + 0.5 * state[3] + 0.1 * state[1] > 0.0 { 1 } else { 0 } }

fn clone_expert() needs { std.tasks.Tasks, std.sys.Fs } fails { std.sys.IoError, heme.FormatError } {
    let env = heme.CartPole.new()
    let data = heme.record(mut env, 10, mut heme.Rng.new(1), expert)
    data.save("expert.safetensors")?
    let loaded = heme.Trajectories.load("expert.safetensors")?
    loaded.check_actions(2)?
    let rng = heme.Rng.new(2)
    let policy = heme.PolicyNet.new([4, 64, 2], 0.01, mut rng)
    let optimizer = heme.Optimizer.new(.AdamW, policy.params, 0.01, 0.0)
    let _ = heme.behaviour_clone(mut policy, mut optimizer, loaded, 64, 300, 1.0, mut rng)
}
```

## Actors and a learner

`Impala.round` has each `Actor` collect a batch on its own task, then updates
once. Actors keep their own copy of the policy; V-trace corrects for a stale one.
Rounds are synchronous: the learner waits for every actor.

Across processes or machines, the learner calls `run_learner` on a TCP listener
and each actor calls `run_actor`. Give actors distinct seeds: the learner orders
batches by them, so the result is bit for bit that of the same actors on threads,
listed in ascending seed order. See
[examples/rl_distributed.blood](../examples/rl_distributed.blood).

* **There is no authentication or encryption.** Anyone who can reach the port can
  join as an actor and steer what is learned. Use localhost, a private network or
  a tunnel.
* Incoming messages are limited to 64 MiB and checked for shape and range; an
  actor that sends bad data, closes or stays silent past the timeout is dropped.
* Waiting for actors to connect has no timeout, and actors are not replaced once
  the run has started. Start the learner first.

## Not here

Recurrent policies, image observations, continuous PPO, continuous vectorized
environments, multi-agent training, asynchronous actors, learner checkpoints and
GPU training.
