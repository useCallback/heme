# What to run before a pull request: check, lint, test, then build and run the
# examples. `-Quick` skips the examples.
param([switch]$Quick)
$ErrorActionPreference = 'Stop'

function Invoke-Blood {
    blood @args
    if ($LASTEXITCODE -ne 0) { throw "failed: blood $args" }
}

Push-Location (Join-Path $PSScriptRoot '..')
try {
    . .\scripts\preflight.ps1
    Invoke-Blood check
    Invoke-Blood lint
    Invoke-Blood test --timeout 180
    if (-not $Quick) {
        foreach ($name in 'autograd', 'dataframe', 'custom_model', 'sampling', 'lora', 'models', 'rl', 'rl_pendulum', 'rl_distributed', 'selfplay', 'llm_rl', 'char_gpt') {
            Write-Output "== example: $name"
            Invoke-Blood run "heme_examples.$name.main"
        }
    }
    Write-Output 'all checks passed'
} finally {
    Pop-Location
}
