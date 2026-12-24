<p align="center">
  <img src="assets/banner.svg" alt="DeepZero — Zero-token deep web search MCP & CLI for AI agents" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/roman10899/deepzero/actions/workflows/ci.yml"><img src="https://github.com/roman10899/deepzero/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/nav__tokens-0-10b981" alt="Nav tokens: 0" />
  <img src="https://img.shields.io/badge/MCP-ready-22d3ee" alt="MCP Ready" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-64748b" alt="MIT License" /></a>
</p>

<p align="center">
  <b>DeepZero</b> searches the web, crawls 2–4 hops deep using <b>local CPU embeddings + BM25</b> (zero LLM tokens for navigation), and returns <b>programmatically verified citations</b> — as a lean CLI/REPL or an MCP server for AI agents.
</p>

---

## Why DeepZero?

Most open-source deep researchers burn LLM calls on every hop, require Docker stacks, or demand paid search API keys. DeepZero keeps navigation local and free.

| Tool | Nav LLM tokens | Paid keys | Stack | Best fit |
|---|:---:|:---:|---|---|
| **Perplexica** | Yes | Optional | Docker + Web UI + SearXNG | Self-hosted Perplexity clone |
| **local-deep-research** | High (multi-step) | No | Ollama + multi-query loops | Long local SimpleQA runs (30s–3m) |
| **gpt-researcher** | High (~$1.30/run) | Yes | Heavy Python pipeline | Multi-minute deep reports |
| **deer-flow** | Very high (100k+ ctx) | Yes | LangGraph + sandboxes | Multi-agent research suites |
| **DeepZero** | **`0`** | **No** | **Single CLI + MCP (SQLite + CPU ONNX)** | **Fast, low-token retrieval & verified citations** |

---

## Quick Start

### 1. Plug into an AI Agent (MCP — recommended)

Add `deepzero-mcp` to Claude Code, Cursor, Codex, or Antigravity:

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

Exposes **`deep_search(query, seed_url=None, max_depth=3, max_pages=20, mode="web", timeout_sec=45.0)`** returning compact Markdown with inline `[1]` citations, verified quotes, `sources_read: N`, and explicit guardrails when zero claims verify.  
*(If Ollama is offline, MCP cleanly falls back to returning top locally ranked chunks.)*

### 2. Install the CLI (`dz`)

**One-liner with `uv tool`:**
```bash
uv tool install git+https://github.com/roman10899/deepzero.git
```

**Or clone & run the cross-platform installer:**
```powershell
# Windows (PowerShell)
git clone https://github.com/roman10899/deepzero.git
cd deepzero
.\install.ps1                   # adds global `dz` (+ optional Playwright Chromium)
.\install.ps1 -SkipChromium     # lighter install without browser fallback
```

```bash
# macOS / Linux
git clone https://github.com/roman10899/deepzero.git
cd deepzero
./install.sh                    # adds global `dz`
./install.sh --skip-chromium    # lighter install without browser fallback
```

> **Optional LLM:** Install [Ollama](https://ollama.com) for grounded standalone synthesis (`qwen3.5:4b` auto-starts on run and stops on exit). Zero-LLM mode (`dz fast`) and automatic fallback work without Ollama or a GPU.

---

## Real Output

Captured from `dz fast "python asyncio gather return_exceptions" --mode docs`:

```text
DeepZero: python asyncio gather return_exceptions
├── [HIT 0.75] https://superfastpython.com/asyncio-gather-exception (d=0, cache, chunks=12)
├── [HIT 0.72] https://stackoverflow.com/questions/54987361/... (d=0, http, chunks=2)
├── [HIT 0.70] https://stackoverflow.com/questions/30361824/... (d=0, http, chunks=4)
├── [HIT 0.73] https://docs.python.org/3/library/asyncio-task.html (d=0, http, chunks=4)
├── [HIT 0.80] https://runebook.dev/en/docs/python/library/asyncio-exceptions (d=0, http, chunks=7)
└── [HIT 0.80] https://www.pythontutorial.net/python-concurrency/python-asyncio-gather (d=0, http, chunks=18)
┌──────────────────────────────────────────────────────────────────────┐
│ Visited: 6 | Cached: 1 | Pruned: 1 | Nav tok: 0 | Ext tok: 0 | 4.0s │
└──────────────────────────────────────────────────────────────────────┘
```

---

## CLI & Interactive REPL

```bash
dz                          # interactive REPL (keeps FastEmbed + Ollama warm)
dz "your question"          # deep crawl + grounded answer (auto-stops Ollama on exit)
dz fast "your question"     # instant zero-LLM retrieval (0 tokens, depth=1, 6 pages)
dz deep "your question"     # thorough multi-hop search (depth=3, 15 pages, 60s)
dz stop                     # stop any running Ollama process cleanly
```

| REPL command | Action |
|---|---|
| `<question>` | Search using current focus mode & LLM setting |
| `/fast <query>` | Instant zero-LLM retrieval (`0` tokens) |
| `/deep <query>` | Multi-hop crawl (`depth=3`, `15` pages, `60s`) |
| `/mode <name>` | Switch focus mode: `web`, `docs`, `code`, `academic`, `ru` |
| `/llm on\|off` | Toggle local LLM synthesis |
| `/history` | Show recent saved searches |
| `/status` | Show runtime health table |
| `/help` | Show commands |
| `exit` / `Ctrl+C` | Quit and stop managed Ollama |

### Maintenance & Power Flags
```bash
dz "tokio spawn_blocking vs rayon" --mode code
dz "attention mechanism" --mode academic --depth 2
dz "python asyncio" --no-llm --json
dz "python asyncio" --seed-url https://docs.python.org/3/library/asyncio.html
dz status | doctor | history | eval | eval --live
dz cache stats | clear
```

---

## Architecture

```mermaid
flowchart LR
    Q["Query (EN / RU)"] --> S["Multi-Provider Search<br/>ddgs · ddg_lite · Wiki · arXiv · GitHub"]
    S --> F["Best-First Frontier<br/>Branch Decay · Trap Guards"]
    F --> H["Hybrid Fetcher<br/>SQLite Cache → Public JSON APIs → curl_cffi → Playwright"]
    H --> R["2-Stage Local Scorer (CPU)<br/>potion-128M + MiniLM-L12 · RRF + MMR"]
    R -- "unvisited links (0 nav tok)" --> F
    R --> E["Single-Shot Extractor<br/>XML Fence · chunk_id · 25+ char Quote Check"]
    E --> O["Grounded Answer + [1] Sources<br/>CLI / REPL / MCP"]
```

- **Search (`search.py`):** Cyrillic-aware routing (`ru-ru`/`us-en`), `A vs B` / `A против B` fan-out, `1.2s` grace window, RRF (`k=30`) + mirror dedupe + `max_per_domain=2`.
- **Fetch (`fetcher.py`):** StackExchange v2.3 API (bypasses SO `403`), Wikipedia Action API, GitHub README API, `__NEXT_DATA__` SSR recovery, SSRF-guarded `curl_cffi`, lightweight Playwright SPA fallback.
- **Scoring (`scorer.py`):** Stage-1 `minishlab/potion-multilingual-128M` (`~4.8ms` / 50 links) + Stage-2 `MiniLM-L12` gated RRF (`k=60`) + MMR (`lambda=0.72`), bibliography noise filter, `nav_tokens == 0`.
- **Extraction (`extractor.py`):** Lean `chunk_id` JSON schema, U-shaped context order, Jaccard dedup, Russian `«»`/`ё` quote normalization, deduplicated inline `[1]` citations, Ollama-first (`qwen3.5:4b`) + OpenAI-compatible option.

---

## Measured Benchmarks

| Metric | Before (v0.1 / v0.2) | Now (v0.3–v0.5) | Improvement |
|---|---|---|---|
| Blind EN crawl (5 live sites, no cache) | `18.1s` (2× 403, 1× timeout) | **`2.3s` (5/5 HIT, 0 err)** | **7.9× faster** |
| Blind EN / RU extraction tokens | `2,782 / 3,128` | **`1,653 / 1,695`** | **−41% to −46%** |
| 50-link CPU scoring latency | `376 ms` | **`4.84 ms`** | **77× faster** |
| Retrieval `R@3 / R@6 / MRR` (20 EN/RU queries) | `0.75 / 0.95 / 0.641` | **`0.95 / 1.00 / 0.877`** | **+0.20 R@3** |
| Bibliography noise in top-6 (`N@6`) | `0.177` | **`0.000`** | **100% eliminated** |
| Offline SimpleQA-lite eval (`deepzero eval`) | — | **`6/6 PASS (nav_tokens: 0)`** | — |

---

## Security & Politeness

- **SSRF protection:** DNS validation blocks RFC1918, loopback, link-local (`169.254.169.254`), CGNAT, and IPv4-mapped IPv6 on every hop and subrequest.
- **Prompt-injection defense:** Strips hidden DOM text (`display:none`, `opacity:0`, `font-size:0`, `[hidden]`, `[aria-hidden="true"]`, comments, zero-width Unicode) and fences chunks in `<untrusted_chunk id="N">` tags.
- **Hallucination guard:** Every claim requires a normalized 25+ char substring match against its fetched chunk; unverified items are dropped.
- **Respectful crawling:** Honors `robots.txt`, per-domain async semaphores, and polite pacing. Uses official public APIs and **does not** bypass CAPTCHAs or anti-bot challenges.

---

## Development

```bash
uv sync
uv run pytest -q        # 67 passed
uv run deepzero eval    # 6/6 offline SimpleQA-lite suite
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md). Released under the [MIT License](LICENSE).
