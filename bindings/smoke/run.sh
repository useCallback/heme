#!/usr/bin/env bash
# Installs one release package into an empty directory and runs its smoke test.
#
#   bindings/smoke/run.sh <python|node|nuget|r> <packages dir> <model dir>
#
# Needs only that language: no Blood, and nothing from this checkout's bindings.
set -euo pipefail

kind="$1"
packages="$(cd "$2" && pwd)"
model="$(cd "$3" && pwd)"
smoke="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'cd /; rm -rf "$work"' EXIT
unset HEME_LIB

# Windows programs do not understand Git Bash paths.
if command -v cygpath >/dev/null; then
  packages="$(cygpath -m "$packages")" model="$(cygpath -m "$model")"
  smoke="$(cygpath -m "$smoke")" work="$(cygpath -m "$work")"
fi
cd "$work"

case "$kind" in
  python)
    py=python3
    "$py" -c "" >/dev/null 2>&1 || py=python
    "$py" -m venv venv
    bin=venv/bin
    [[ -d venv/Scripts ]] && bin=venv/Scripts
    # --no-index: only a wheel matching this platform can satisfy it.
    "$bin/python" -m pip install --quiet --no-index --find-links "$packages" heme
    "$bin/python" "$smoke/smoke.py" "$model"
    ;;
  node)
    echo '{ "private": true }' > package.json
    npm install --no-audit --no-fund "$packages"/heme-*.tgz
    node "$smoke/smoke.js" "$model"
    ;;
  nuget)
    version="$(basename "$packages"/Heme.*.nupkg .nupkg)"
    version="${version#Heme.}"
    export NUGET_PACKAGES="$work/cache"
    cp "$smoke/Smoke.cs" .
    cat > Smoke.csproj <<PROJECT
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net8.0</TargetFramework>
  </PropertyGroup>
  <ItemGroup>
    <PackageReference Include="Heme" Version="[$version]" />
  </ItemGroup>
</Project>
PROJECT
    dotnet restore --source "$packages"
    dotnet run --no-restore -- "$model"
    ;;
  r)
    mkdir library
    export R_LIBS_USER="$work/library"
    Rscript -e 'install.packages("jsonlite", lib = Sys.getenv("R_LIBS_USER"), repos = Sys.getenv("CRAN", "https://cloud.r-project.org"))'
    R CMD INSTALL --library="$work/library" "$packages"/heme_*.tar.gz
    Rscript "$smoke/smoke.R" "$model"
    ;;
  *) echo "unknown package kind: $kind" >&2; exit 1 ;;
esac
