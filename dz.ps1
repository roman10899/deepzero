param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$ArgsList
)

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"

Push-Location $ProjectDir
try {
    if (-not $ArgsList -or $ArgsList.Count -eq 0) {
        uv run deepzero up
    } elseif ($ArgsList[0] -in @("stop", "down", "kill")) {
        uv run deepzero down --force-ollama
    } elseif ($ArgsList[0] -in @("up", "start", "ui", "web")) {
        uv run deepzero up @($ArgsList | Select-Object -Skip 1)
    } elseif ($ArgsList[0] -in @("status", "chat", "doctor", "cache", "search", "history", "eval")) {
        uv run deepzero @ArgsList
    } else {
        uv run deepzero search @ArgsList
    }
} finally {
    Pop-Location
}
