---
name: heme-dev
description: Change the Heme library itself. Use when adding an operator, model architecture, file format, ONNX operator or kernel to Heme, or fixing a bug in it.
---

# Developing Heme

Read `AGENTS.md` first. Verify each change in this order: `blood check`,
`blood test`, `blood lint`, then the comparison in `docs/testing.md`.

## Recipes

**Autograd op.** `Op` variant and method in `autograd/graph.blood`; gradient in
`autograd/backward.blood`; inputs and ONNX form in `onnx/export.blood`; a `kind`
in the finite-difference test. Keep test inputs away from kinks and huge values,
or the numeric gradient is wrong while the op is right.

**Model architecture.** A file in `models/` using Transformers' parameter names;
a variant of `CausalLm`; config reading and writing in `models/checkpoint.blood`
that refuses unsupported options; a `build` branch in `tools/parity.py` and the
name in `checks/parity.blood`. Done means logits, every gradient and cached
generation match, and Transformers loads what Heme saves.

**ONNX operator.** A branch in `evaluate` (`onnx/run.blood`), covered by an export
in `tools/onnx_check.py`.

**File format.** Parser and writer in `io/`; bound every size from the file
(`checked_numel`); add it to the round-trip and corruption tests; cross-check in
`tools/compat.py`.

## When a comparison fails

Compare the smallest thing first: one op's output, then its gradient, then a
layer. Do not loosen a tolerance to pass.
