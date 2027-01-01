#!/bin/sh
# Builds the `heme` command and installs it to $PREFIX/bin (default ~/.local).
set -eu
cd "$(dirname "$0")/.."
. scripts/preflight.sh
suffix=""
case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*) suffix=".exe" ;; esac
bin="${PREFIX:-$HOME/.local}/bin"
mkdir -p build "$bin"
rm -f "build/heme$suffix"
blood build heme_cli.main -o "build/heme$suffix"
[ -f "build/heme$suffix" ] || { echo "error: the build produced no binary; see the messages above." >&2; exit 1; }
cp "build/heme$suffix" "$bin/"
echo "installed $bin/heme$suffix"
case ":$PATH:" in *":$bin:"*) ;; *) echo "add $bin to PATH to run it as \`heme\`" ;; esac
