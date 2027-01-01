#!/usr/bin/env bash
# Builds the release packages from prebuilt native libraries.
#
#   bindings/package.sh <version> <natives dir> <output dir> [python node nuget r]
#
# <natives dir> has one folder per .NET runtime id (linux-x64, linux-arm64,
# win-x64, osx-arm64), each holding the library; a macOS folder also holds
# `minos`, the oldest macOS the library runs on. Absent platforms are left out.
set -euo pipefail

version="$1"
natives="$(cd "$2" && pwd)"
mkdir -p "$3"
out="$(cd "$3" && pwd)"
shift 3
wanted="${*:-python node nuget r}"
root="$(cd "$(dirname "$0")/.." && pwd)"
b="$root/bindings"

[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "version must be X.Y.Z, not $version" >&2; exit 1; }

sed -i.bak "s/^version = \".*\"/version = \"$version\"/" "$b/python/pyproject.toml"
sed -i.bak "s/\"version\": \".*\"/\"version\": \"$version\"/" "$b/node/package.json"
sed -i.bak "s|<Version>.*</Version>|<Version>$version</Version>|" "$b/csharp/Heme/Heme.csproj"
sed -i.bak "s/^Version: .*/Version: $version/" "$b/r/heme/DESCRIPTION"
rm "$b/python/pyproject.toml.bak" "$b/node/package.json.bak" "$b/csharp/Heme/Heme.csproj.bak" "$b/r/heme/DESCRIPTION.bak"

platforms=()
for rid in linux-x64 linux-arm64 win-x64 osx-arm64; do
  [[ -d "$natives/$rid" ]] && platforms+=("$rid")
done
[[ ${#platforms[@]} -gt 0 ]] || { echo "no libraries in $natives" >&2; exit 1; }

library() {
  case "$1" in
    win-*) echo heme_c.dll ;;
    osx-*) echo libheme_c.dylib ;;
    *) echo libheme_c.so ;;
  esac
}

# The Linux tags are the manylinux image the library is built in.
wheel_platform() {
  case "$1" in
    linux-x64) echo manylinux_2_28_x86_64 ;;
    linux-arm64) echo manylinux_2_28_aarch64 ;;
    win-x64) echo win_amd64 ;;
    osx-arm64) echo "macosx_$(tr . _ < "$natives/$1/minos")_arm64" ;;
  esac
}

node_platform() { local p="${1/win-/win32-}"; echo "${p/osx-/darwin-}"; }

r_platform() {
  case "$1" in
    linux-x64) echo linux-x86_64 ;;
    linux-arm64) echo linux-aarch64 ;;
    win-x64) echo windows-x86_64 ;;
    osx-arm64) echo darwin-arm64 ;;
  esac
}

for kind in $wanted; do
  case "$kind" in
    python)
      cp "$root/LICENSE" "$b/python/LICENSE"
      for rid in "${platforms[@]}"; do
        rm -rf "$b/python/build" "$b/python/heme.egg-info"
        rm -f "$b"/python/heme/*.{so,dll,dylib}
        cp "$natives/$rid/$(library "$rid")" "$b/python/heme/"
        tag="$(wheel_platform "$rid")"
        HEME_WHEEL_PLATFORM="$tag" python -m pip wheel --quiet --no-deps -w "$out" "$b/python"
      done
      rm -rf "$b/python/build" "$b/python/heme.egg-info" "$b/python/LICENSE"
      rm -f "$b"/python/heme/*.{so,dll,dylib}
      ;;
    node)
      cp "$root/LICENSE" "$b/node/LICENSE"
      rm -rf "$b/node/prebuilds"
      for rid in "${platforms[@]}"; do
        dir="$b/node/prebuilds/$(node_platform "$rid")"
        mkdir -p "$dir"
        cp "$natives/$rid/$(library "$rid")" "$dir/"
      done
      (cd "$b/node" && npm pack --silent --pack-destination "$out")
      rm -rf "$b/node/prebuilds" "$b/node/LICENSE"
      ;;
    nuget)
      rm -rf "$b/csharp/Heme/runtimes"
      for rid in "${platforms[@]}"; do
        mkdir -p "$b/csharp/Heme/runtimes/$rid/native"
        cp "$natives/$rid/$(library "$rid")" "$b/csharp/Heme/runtimes/$rid/native/"
      done
      dotnet pack "$b/csharp/Heme" -c Release -o "$out" --nologo
      rm -rf "$b/csharp/Heme/runtimes"
      ;;
    r)
      rm -rf "$b/r/heme/inst"
      for rid in "${platforms[@]}"; do
        dir="$b/r/heme/inst/lib/$(r_platform "$rid")"
        mkdir -p "$dir"
        cp "$natives/$rid/$(library "$rid")" "$dir/"
      done
      (cd "$out" && R CMD build "$b/r/heme")
      rm -rf "$b/r/heme/inst"
      ;;
    *) echo "unknown package kind: $kind" >&2; exit 1 ;;
  esac
done
ls -l "$out"
