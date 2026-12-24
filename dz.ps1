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
        uv run dz chat
    } elseif ($ArgsList[0] -in @("stop", "down", "kill")) {
        uv run dz down --force-ollama
    } else {
        uv run dz @ArgsList
    }
} finally {
    Pop-Location
}
