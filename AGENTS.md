# Agent guide

Heme is a machine learning library in Blood, a pre-alpha language. Do not guess
Blood syntax from Rust: run `blood guide`, `blood guide traps`, `blood guide std`.

## Commands

```sh
blood check                                   # fast: types and ownership
blood lint                                    # must stay clean
blood test                                    # no Python needed
blood build heme_cli.main -o build/heme       # .exe on Windows
blood run heme_examples.autograd.main
```

After a build, look for `ok: built`: a failed build leaves the old binary.

## Map

`heme/` library (no `main`, no FFI), `cli/` command, `gpu/` FFI, `checks/`
comparisons with PyTorch and friends, `examples/`, `tools/` Python halves of the
checks, `docs/`. Details: [docs/architecture.md](docs/architecture.md).

## Rules

- Changing model, format, ONNX, tokenizer, DataFrame or maths behaviour: run the
  matching check in [docs/testing.md](docs/testing.md).
- User-visible changes: update `docs/` and `CHANGELOG.md`. Code samples in docs
  must compile.
- Never `assert` on file contents; return `FormatError` / `ModelError`.
- Never report something as working that has not run. CUDA has not.
- Keep compatibility and speed claims reproducible.

## Blood pitfalls

- `copy` and `clone` are reserved method names; tensors use `dup`.
- No `as` casts: `.to_f32()`, `.to_u64()`.
- `mut` / `move` appear at call sites too.
- Threaded ops need `std.tasks.Tasks` in `needs`, up through every caller.
- Call `Graph.reset` between training steps; old `Var`s are then invalid.
- `test`, `region` and `recur` are keywords.
- Positional enum patterns name every field with `_`.
- Only an entry `main` can `provide { std.Unsafe }`, and only in an `ffi` package.
- The repository head of Blood can be ahead of the 0.0.28 release std.

`skills/heme-dev/SKILL.md` has recipes for common changes.
