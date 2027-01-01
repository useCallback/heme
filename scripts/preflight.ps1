# Dot-sourced by the other scripts: explains what is missing before Blood does.
$bloodVersion = '0.0.28'

if (-not (Get-Command blood -ErrorAction SilentlyContinue)) {
    throw 'blood is not on PATH. Install Blood and LLVM as described in docs/getting-started.md.'
}
$found = blood --version
if ($found -notlike "* $bloodVersion *") {
    Write-Warning "Heme is tested with Blood $bloodVersion, found: $found"
}
if ($env:BLOOD_CC) {
    if (-not (Get-Command $env:BLOOD_CC -ErrorAction SilentlyContinue)) {
        throw "BLOOD_CC is not a program: $env:BLOOD_CC"
    }
} elseif (-not (Get-Command clang -ErrorAction SilentlyContinue)) {
    Write-Warning 'clang is not on PATH; if the build fails, install LLVM or set BLOOD_CC to clang.exe.'
}
