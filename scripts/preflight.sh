# Sourced by the other scripts: explains what is missing before Blood does.
BLOOD_VERSION=0.0.28

if ! command -v blood >/dev/null 2>&1; then
    echo "error: blood is not on PATH." >&2
    echo "  Linux: curl -fsSL https://blood-lang.org/install.sh | sh" >&2
    echo "         export PATH=\"\$HOME/.blood/bin:\$PATH\"" >&2
    echo "  Windows and details: docs/getting-started.md" >&2
    exit 1
fi
case "$(blood --version)" in
    *" $BLOOD_VERSION "*) ;;
    *) echo "warning: Heme is tested with Blood $BLOOD_VERSION, found: $(blood --version)" >&2 ;;
esac
if [ -n "${BLOOD_CC:-}" ]; then
    if ! command -v "$BLOOD_CC" >/dev/null 2>&1; then
        echo "error: BLOOD_CC is not a program: $BLOOD_CC" >&2
        exit 1
    fi
elif ! command -v clang >/dev/null 2>&1; then
    echo "warning: clang is not on PATH; if the build fails, install Clang 16+ or set BLOOD_CC." >&2
fi
if [ -r /proc/cpuinfo ] && ! grep -qw avx2 /proc/cpuinfo; then
    echo "warning: this CPU does not report AVX2, which Heme needs." >&2
fi
