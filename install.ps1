# One-command DeepZero installer for Windows (PowerShell)
param(
    [switch]$SkipChromium
)

$ErrorActionPreference = "Stop"

Write-Host "=== DeepZero Installer ===" -ForegroundColor Cyan

# 1. Install uv if missing
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    if (-not (Test-Path "$env:USERPROFILE\.local\bin\uv.exe")) {
        Write-Host "[1/4] Installing uv..." -ForegroundColor Yellow
        irm https://astral.sh/uv/install.ps1 | iex
    }
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
} else {
    Write-Host "[1/4] uv already installed." -ForegroundColor Green
}

# 2. Sync Python environment & optional Playwright Chromium
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $ProjectDir
try {
    Write-Host "[2/4] Installing Python dependencies..." -ForegroundColor Yellow
    uv sync
    if ($SkipChromium) {
        Write-Host "[3/4] Skipping Playwright Chromium (--SkipChromium)." -ForegroundColor Gray
    } else {
        Write-Host "[3/4] Installing Playwright Chromium (SPA JS fallback)..." -ForegroundColor Yellow
        uv run playwright install chromium
    }
} finally {
    Pop-Location
}

# 3. Create global `dz` shim in ~/.local/bin
$BinDir = "$env:USERPROFILE\.local\bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
$ShimPath = Join-Path $BinDir "dz.cmd"
@"
@echo off
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
uv --directory "$ProjectDir" run dz %*
"@ | Set-Content -Path $ShimPath -Encoding ASCII
Write-Host "[4/4] Installed global 'dz' command -> $ShimPath" -ForegroundColor Green

# Ensure ~/.local/bin is in user PATH
$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not $UserPath -or ($UserPath.Split(";") -notcontains $BinDir)) {
    Write-Host "NOTE: Add '$BinDir' to your PATH to run 'dz' from any new terminal." -ForegroundColor Yellow
}

# 4. Ollama hint
if (-not (Get-Command ollama -ErrorAction SilentlyContinue) -and -not (Test-Path "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe")) {
    Write-Host "Optional: install Ollama for local LLM answers: winget install -e --id Ollama.Ollama" -ForegroundColor Gray
    Write-Host "Zero-LLM mode (dz fast `"your query`") works right away!" -ForegroundColor Gray
}

Write-Host "`nDone! Commands:" -ForegroundColor Green
Write-Host "  dz                  # interactive REPL (keeps models warm)"
Write-Host "  dz `"your question`"  # search + grounded answer"
Write-Host "  dz fast `"query`"     # instant zero-LLM retrieval (0 tokens)"
Write-Host "  dz deep `"query`"     # thorough multi-hop search"
Write-Host "  dz stop             # stop Ollama cleanly"
