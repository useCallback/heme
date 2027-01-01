---
name: heme-dev
description: Change the Heme library or `heme` command itself (Blood language). Use when adding an operator, layer, model architecture, optimizer, tokenizer part, file format, ONNX operator, CLI command or server feature to Heme, or fixing a bug in it.
---

# Developing Heme

Read `AGENTS.md` first; `docs/architecture.md` maps the code. Verify each change
in this order: `blood check`, `blood test`, `blood lint`, then the comparison in
`docs/testing.md`. Update the docs and `CHANGELOG.md` for user-visible changes.

Planned work with IDs and starting points is in `docs/roadmap.md`. Code samples
in docs must compile, and README section headings feed the website
(`website/scripts/sync.mjs`).

## Recipes

**Autograd op.** `Op` variant and method in `heme/autograd/graph.blood`; gradient
in `heme/autograd/backward.blood`; inputs and ONNX form in
`heme/onnx/export.blood`; a case in the finite-difference test. Keep test inputs
away from kinks and huge values, or the numeric gradient is wrong while the op is
right.

**Model architecture.** A file in `heme/models/` using Transformers' parameter
names; a variant of `CausalLm`; config reading and writing in
`heme/models/checkpoint.blood` that refuses unsupported options; compilation in
`heme/infer/engine.blood`; LoRA targets in `heme/train/lora.blood`; a `build`
branch in `tools/parity.py` and the name in `checks/parity.blood`. The compiler
points out the other `CausalLm` matches. Done means logits, every gradient and
cached generation match, and Transformers loads what Heme saves.

**Environment or RL algorithm.** `heme/rl/`; implement the `Environment` trait,
keep `terminated` and `truncated` distinct, and add a seeded test in
`heme/tests/rl_tests.blood`.

**ONNX operator.** A branch in `evaluate` (`heme/onnx/run.blood`), covered by an
export in `tools/onnx_check.py`.

**File format.** Parser and writer in `heme/io/`; bound every size from the file
(`checked_numel`); add it to the round-trip and corruption tests; cross-check in
`tools/compat.py`.

**Tokenizer or chat template.** `heme/text/`; refuse what is not implemented;
add the model to `tools/tokenizer_check.py` (downloads).

**CLI or server.** `cli/`; update `USAGE` in `cli/main.blood`, `docs/cli.md` or
`docs/serving.md`. Network input must never trap: tests in `cli/http_tests.blood`.

## Blood traps that bite here

- Not Rust: `blood guide`, `blood guide traps`.
- A function calling threaded ops needs `std.tasks.Tasks`, and so do its callers.
- Read parameters cannot be passed `mut`; declare `mut p: T`.
- Integer `+ - *` trap on overflow and conversions wrap: check sizes that come
  from files or the network before arithmetic.
- `std.Map` is unseeded: use `std.SecureMap` for untrusted keys.
- `v.get(i)`, `Vec.slice` clone: use `v[i]`, `view_of()[a..b]`.

## When a comparison fails

Compare the smallest thing first: one op's output, then its gradient, then a
layer. Do not loosen a tolerance to pass.
