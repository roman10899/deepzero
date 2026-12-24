# DeepZero v0.5

Ultra-token-efficient terminal & MCP deep web navigator with **zero LLM tokens for navigation**, **single-shot grounded extraction**, **inline `[1]` citations**, **Focus Modes (`web|docs|code|academic|ru`)**, **public JSON API fast-paths**, and **zero-config free defaults**.

No Web UI, no Docker, no paid API keys — just `dz` in your terminal (or `deepzero-mcp` in your editor).

## Quick Install

### Windows (PowerShell)
```powershell
git clone https://github.com/roman10899/deepzero.git
cd deepzero
.\install.ps1                  # adds global `dz` command (+ optional Playwright Chromium)
# or skip Chromium for a lighter install:
.\install.ps1 -SkipChromium
```

### macOS / Linux
```bash
git clone https://github.com/roman10899/deepzero.git
cd deepzero
./install.sh                   # adds global `dz` command
# or:
./install.sh --skip-chromium
```

### Via `uv tool` (no clone needed)
```bash
uv tool install git+https://github.com/roman10899/deepzero.git
```

> **Optional LLM:** Install [Ollama](https://ollama.com) for local grounded synthesis (`qwen3.5:4b` auto-starts on run and stops on exit). Without Ollama, `dz fast` and automatic fallback still return top ranked chunks at **0 tokens**.

## Usage

```bash
dz                          # interactive REPL (keeps FastEmbed + Ollama warm)
dz "your question"          # deep search + grounded answer (auto-stops Ollama on exit)
dz fast "your question"     # instant zero-LLM retrieval (0 tokens, depth=1, 6 pages)
dz deep "your question"     # thorough multi-hop search (depth=3, 15 pages, 60s)
dz stop                     # stop any running Ollama process cleanly
```

### Interactive REPL Commands (`dz`)
| Command | Action |
|---|---|
| `<question>` | Search with current mode and LLM setting |
| `/fast <query>` | Instant zero-LLM search (`0` tokens) |
| `/deep <query>` | Multi-hop deep crawl (`depth=3`, `15` pages, `60s`) |
| `/mode <name>` | Switch focus mode: `web`, `docs`, `code`, `academic`, `ru` |
| `/llm on\|off` | Toggle local LLM synthesis |
| `/history` | Show recent saved searches |
| `/status` | Show runtime health table |
| `/help` | Show commands |
| `exit` / `Ctrl+C` | Exit and stop managed Ollama |

### Useful Flags & Maintenance
```bash
dz "tokio spawn_blocking vs rayon" --mode code
dz "attention mechanism" --mode academic --depth 2
dz "python asyncio" --no-llm --json
dz "python asyncio" --seed-url https://docs.python.org/3/library/asyncio.html
dz status
dz doctor
dz history
dz eval                     # offline 6-case SimpleQA-lite benchmark
dz cache stats | clear
```

## MCP Server (`deepzero-mcp`)

Exposes `deep_search(query, seed_url=None, max_depth=3, max_pages=20, mode="web", timeout_sec=45.0)`:

```json
{
  "mcpServers": {
    "deepzero": {
      "command": "uv",
      "args": ["--directory", "/path/to/deepzero", "run", "deepzero-mcp"],
      "env": {
        "DEEPZERO_LLM_PROVIDER": "ollama",
        "DEEPZERO_LLM_MODEL": "qwen3.5:4b",
        "DEEPZERO_LLM_BASE_URL": "http://localhost:11434"
      }
    }
  }
}
```

## Architecture Highlights
- **Zero-LLM Two-Stage Scoring (`scorer.py`)**: Stage-1 `minishlab/potion-multilingual-128M` (`~4.8ms` / 50 links) + Stage-2 `MiniLM-L12` gated RRF (`k=60`) + MMR (`lambda=0.72`), bibliography noise filtering, `nav_tokens == 0`.
- **Multi-Provider Cyrillic-Aware Search (`search.py`)**: `ddgs` (`ru-ru`/`us-en`), `ddg_lite`, Wikipedia API, arXiv Atom API (`academic`), GitHub Repo Search API (`code`), RRF (`k=30`), `A vs B` / `A против B` fan-out.
- **Public API Fast-Paths & SSR Recovery (`fetcher.py`)**: StackExchange v2.3 API, Wikipedia Action API, GitHub README API, `__NEXT_DATA__` SSR extraction, SSRF-guarded `curl_cffi`, optimized Playwright fallback.
- **Grounded Single-Shot Extractor (`extractor.py`)**: Lean `chunk_id` schema, U-shaped context ordering, XML prompt-injection fencing, programmatic 25+ char substring quote verification (RU `«»`/`ё` aware), deduplicated inline `[1]` citations.
- **Security & Politeness (`security.py`)**: SSRF/DNS blocking on every hop and subrequest, DOM hidden-text/comment/zero-width Unicode stripping, `robots.txt` + per-domain pacing, anti-bot detection (never bypasses CAPTCHAs).

## Measured Performance (v0.3–v0.4)
| Benchmark | Before | Now |
|---|---|---|
| Blind EN crawl (5 live sites) | `18.1s` (2× 403, 1× timeout) | **`2.3s` (5/5 HIT, 0 err)** |
| Blind EN / RU `Extract tokens` | `2,782 / 3,128` | **`1,653 / 1,695` (−41% to −46%)** |
| 50-link CPU scoring | `376 ms` | **`4.84 ms` (77× faster)** |
| Retrieval `R@3 / R@6 / MRR` | `0.75 / 0.95 / 0.641` | **`0.95 / 1.00 / 0.877`** |
| Bibliography noise `N@6` | `0.177` | **`0.000`** |
