#!/bin/sh
# Builds the `heme` command and installs it to $PREFIX/bin (default ~/.local).
set -eu
cd "$(dirname "$0")/.."
command -v blood >/dev/null 2>&1 || { echo "blood is not on PATH; see docs/getting-started.md" >&2; exit 1; }
suffix=""
case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*) suffix=".exe" ;; esac
mkdir -p build "${PREFIX:-$HOME/.local}/bin"
rm -f "build/heme$suffix"
blood build heme_cli.main -o "build/heme$suffix"
cp "build/heme$suffix" "${PREFIX:-$HOME/.local}/bin/"
echo "installed ${PREFIX:-$HOME/.local}/bin/heme$suffix"
