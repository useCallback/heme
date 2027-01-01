# Contributing

Bug reports, fixes and features are welcome, from a typo to a GPU backend.

## Find something to do

The [roadmap](docs/roadmap.md#the-plan) lists items with an ID, a size and where
to start. **S** items need no discussion. For **M** and **L**, open an issue with
the ID first so that two people do not build the same thing. A report from an
NVIDIA, AVX-512 or unusual machine is a contribution too.

## Setup

Install Blood 0.0.28 and Clang 16+ as in
[docs/getting-started.md](docs/getting-started.md). Python is only needed for the
comparisons with other libraries.

## Your first change

```sh
git clone https://github.com/useCallback/heme && cd heme
blood check                 # seconds: types and ownership
blood test                  # the library tests
```

[docs/architecture.md](docs/architecture.md) maps the code;
[`skills/heme-dev/SKILL.md`](skills/heme-dev/SKILL.md) has step-by-step recipes
for a new op, architecture, format or server feature.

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

Update `README.md`, `docs/`, `skills/` and `CHANGELOG.md` with the behaviour.
Claims about compatibility or speed need something that reproduces them. Code
samples must compile.

The [website](https://usecallback.github.io/heme/) is generated from the README
and the Markdown here, so renaming a README section can break it: see
[`website/scripts/sync.mjs`](website/scripts/sync.mjs). To build it:

```sh
cd website && npm ci && npm run build    # also checks links and anchors
```
