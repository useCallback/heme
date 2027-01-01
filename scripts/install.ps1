# Builds the `heme` command and installs it to $env:PREFIX\bin
# (default %LOCALAPPDATA%\heme\bin).
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    . .\scripts\preflight.ps1
    $prefix = if ($env:PREFIX) { $env:PREFIX } else { Join-Path $env:LOCALAPPDATA 'heme' }
    $bin = Join-Path $prefix 'bin'
    New-Item -ItemType Directory -Force build, $bin | Out-Null
    if (Test-Path build\heme.exe) { Remove-Item build\heme.exe }
    blood build heme_cli.main -o build/heme.exe
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path build\heme.exe)) { throw 'build failed; see the messages above' }
    Copy-Item build\heme.exe $bin
    Write-Output "installed $bin\heme.exe (add $bin to PATH)"
} finally {
    Pop-Location
}
