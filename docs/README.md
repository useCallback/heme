# Heme documentation

Heme is a machine learning library and command written in
[Blood](https://github.com/anomalyco/blood). These pages are also the
[website](https://usecallback.github.io/heme/).

## Where to start

| You want to | Read |
|---|---|
| Install Heme and run a first model | [Getting started](getting-started.md) |
| Run, fine-tune and serve a model without writing code | [Command line](cli.md), [Fine-tuning](training.md), [Serving](serving.md) |
| Write your own model in Blood | [Build a custom model](custom-model.md), then the [Library guide](library.md) |
| Call Heme from Python, Node.js, C#, R or C | [Other languages](bindings.md) |
| Know whether your model or file will load | [Model and file formats](formats.md) |
| See where the project is going | [Roadmap](roadmap.md) |
| Change Heme itself | [Architecture](architecture.md), [Testing](testing.md), [Contributing](../CONTRIBUTING.md) |

## Guides

- [Getting started](getting-started.md): requirements, install, first model,
  troubleshooting
- [Command line](cli.md): every command and option
- [Fine-tuning and LoRA](training.md): data, options, checkpoints, reinforcement
  learning
- [Serving](serving.md): the OpenAI-compatible server
- [Build a custom model](custom-model.md): layers, training loop, saving
- [Library guide](library.md): tensors, autograd, language models, data, maths,
  ONNX
- [Other languages](bindings.md): the C ABI and its wrappers
- [`examples/`](../examples/README.md): runnable programs

## Reference and project

- [Model and file formats](formats.md): what loads and what is refused
- [Roadmap](roadmap.md): vision, current state, gaps and plan
- [Architecture](architecture.md): how the code is organised
- [Testing](testing.md): the checks against other libraries
- [Changelog](../CHANGELOG.md)
- [Reinforcement learning](rl.md): environments, algorithms, imitation, parallel training.
- [Self-play and LLM reinforcement learning](rl-selfplay.md): MCTS, AlphaZero, DPO, GRPO.
