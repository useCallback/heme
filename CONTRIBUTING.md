# Contributing

Bug reports, fixes and features are welcome.

## Setup

Install Blood 0.0.28 and Clang 16+ as in
[docs/getting-started.md](docs/getting-started.md). Python is only needed for the
comparisons with other libraries.

## Before a pull request

```sh
./scripts/check.sh          # Linux; Windows: .\scripts\check.ps1
```

This runs `blood check`, `blood lint`, `blood test` and every example;
`--quick` (`-Quick`) leaves the examples out. Lint must be clean. If you touched
models, file formats, ONNX, the tokenizer, DataFrame or maths, also run the
matching check in [docs/testing.md](docs/testing.md) and say which in the pull
request.

Blood is not Rust: `blood guide` and `blood guide traps` cover the differences.
Keep a pull request to one change, with a test for a bug fix.

## Code

- Follow Blood's [style guide](https://github.com/anomalyco/blood/blob/main/docs/style.md).
- Comments explain what the code cannot: invariants, units, layouts, reasons.
- Input from files is untrusted: fail with an error, never `assert`, on bad data.
- Refuse what is unsupported instead of approximating it.
- Bound whatever a file controls, including how often it can repeat the same bytes.
- Behaviour that mirrors another library needs a comparison with that library.
- `blood-lint.json` allows `unwired_export` (a library's API has no caller) and
  `large_copy_struct` (small descriptors of layers).

## Docs

Update `README.md`, `docs/` and `skills/` with the behaviour. Claims about
compatibility or speed need something that reproduces them.
