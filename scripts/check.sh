#!/bin/sh
# What to run before a pull request: check, lint, test, then build and run the
# examples. `--quick` skips the examples.
set -eu
cd "$(dirname "$0")/.."
. scripts/preflight.sh
blood check
blood lint
blood test --timeout 180
if [ "${1:-}" != "--quick" ]; then
    for name in autograd dataframe custom_model sampling lora models rl rl_pendulum rl_distributed selfplay llm_rl char_gpt; do
        echo "== example: $name"
        blood run "heme_examples.$name.main"
    done
fi
echo "all checks passed"
