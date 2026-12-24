# DeepZero v0.4

Ultra-token-efficient deep web navigator with **zero LLM tokens for navigation**, **two-stage multilingual local retrieval**, **Focus Modes (`web|docs|code|academic|ru`)**, **public JSON API fast-paths**, **inline `[1]` citations**, **persistent SQLite history**, **SimpleQA-lite eval**, **security hardening**, and a **one-command Web UI + lifecycle manager**.

## One-Command Launch & Shutdown

```powershell
# Start EVERYTHING (Ollama + qwen3.5:4b + local Web UI at http://127.0.0.1:7860)
# Ctrl+C or "Shutdown All" cleanly stops everything DeepZero started.
.\dz.ps1

# Stop everything cleanly:
.\dz.ps1 stop

# Health dashboard / diagnostics / history / eval / cache:
uv run deepzero status
uv run deepzero doctor
uv run deepzero history
uv run deepzero eval
uv run deepzero eval --live
uv run deepzero cache stats
uv run deepzero cache clear

# Interactive REPL (keeps FastEmbed + Ollama warm in VRAM):
uv run deepzero chat
```

## v0.4 Additions
- **Focus Modes (`--mode web|docs|code|academic|ru`) + `"A vs B"` fan-out**: Free official **arXiv Atom API** in `academic` mode, **GitHub Repo Search API** in `code` mode, mode-tuned domain weights, and non-LLM comparison decomposition (`A vs B` → parallel `A`, `B`, `A vs B` fused via RRF).
- **Inline Citations `[1]` & Deduplicated Sources**: Summary cites `[1]`, `[2]` inline with a single numbered `Sources` list in CLI, Web UI, and MCP Markdown.
- **Global Time Budget (`--timeout-sec`)**: Gracefully drains and returns the best collected chunks when a deadline hits.
- **Persistent SQLite History**: Full reports saved in `history` table (`deepzero history`, `/api/history`, clickable history chips in Web UI).
- **SimpleQA-lite Benchmark (`deepzero eval`)**: Offline 6-case EN/RU/cross-lingual suite + `--live` mode verifying accuracy, `nav_tokens=0`, extraction tokens, and latency.
- **MCP Guardrails**: `deep_search` reports `sources_read: N` and explicitly warns when zero claims pass verbatim quote verification.
- **Ethical Anti-Bot Policy**: Uses legitimate public APIs (StackExchange v2.3, Wikipedia Action API, GitHub API, arXiv API) and standard `curl_cffi` browser-parity headers (`Accept-Language`); does **not** bypass CAPTCHAs or anti-bot challenges (detects `blocked_antibot` and pivots cleanly to alternative sources).

## v0.3 Measured Improvements (Live Benchmarks, Same Hardware)

| Benchmark | v0.1 / v0.2 | **v0.3** | Improvement |
|---|---|---|---|
| Blind EN crawl (5 live sites, no cache) | `18.1s` (2× 403, 1× timeout) | **`2.3s` (5/5 HIT, 0 err)** | **7.9× faster, 100% hit rate** |
| Blind EN `Extract tokens` | `2,782` | **`1,653`** | **−40.6% tokens** |
| Blind RU E2E (no seed, no cache) | failed / `32.0s` | **`16.0s` (5/5 HIT, 4/4 verified)** | **2× faster, works blind on RU** |
| Blind RU `Extract tokens` | `3,128` | **`1,695`** | **−45.8% tokens** |
| 50-link CPU scoring latency | `376 ms` | **`4.84 ms`** | **77× faster** |
| Retrieval `R@3 / R@6 / MRR` (20 EN/RU queries) | `0.75 / 0.95 / 0.641` | **`0.95 / 1.00 / 0.877`** | **+0.20 R@3, +0.236 MRR** |
| Bibliography noise in top-6 (`N@6`) | `0.177` | **`0.000`** | **100% eliminated** |

## Architecture Highlights

- **Multi-Provider Cyrillic-Aware Search (`search.py`)**: Fixes `ddgs` `region` crash (`ru-ru`/`us-en`), routes Cyrillic queries to `ddg_lite` + `ddgs` + Wikipedia `action=query&list=search` (skipping `ddg_html` HTTP 202), collects providers within a `1.2s` grace window, fuses via **RRF (`k=30`) + `LocalScorer(title+snippet+url)` + domain heuristics + mirror dedupe + `max_per_domain=2`**.
- **Public API Fast-Paths & SSR Recovery (`fetcher.py`)**:
  - **StackExchange API v2.3** for StackOverflow/StackExchange Q&A (bypasses `403`, ~230ms warm).
  - **Wikipedia Action API** (`prop=extracts&explaintext=1`, 3.2× faster, 27× smaller, 0 citation markers).
  - **GitHub README API** for repo root URLs.
  - **`__NEXT_DATA__` SSR extractor** (recovers Next.js sites like GeeksForGeeks in ~5ms instead of 8–15s Playwright timeouts).
  - **Optimized Playwright fallback**: aborts images/media/fonts/CSS/ads; `domcontentloaded` + 500ms settle.
- **Two-Stage Retrieval (`scorer.py`)**:
  - Stage 1: `minishlab/potion-multilingual-128M` (512 tok, ~4.8ms for 50 links), B4 bibliography/citation noise filter, strict single-`\n` + Python-comment-safe section chunking (`420` chars / `64` overlap), `Section:` header injection for embeddings only, adaptive `cos >= 0.29` fallback.
  - Stage 2: background-preloaded `MiniLM-L12` contextual rerank with **gated RRF (`k=60`) + MMR (`lambda=0.72`)**.
- **Lean `chunk_id` Single-Shot Extractor (`extractor.py`)**: Omits `verified` and verbose percent-encoded URLs from LLM output and `<untrusted_chunk id="N">` tags (cuts RU decode **−50%**, RU prompt **−28%**, eliminates `@640` JSON truncations), U-shaped ordering, XML prompt-injection fencing, Russian `«»`/`ё` quote verification, `keep_alive="10m"`.
- **Security & Politeness (`security.py`, `fetcher.py`)**: SSRF/DNS blocking on every request, manual redirect hop, and Playwright subrequest; DOM hidden-text/comment/`sup.reference`/zero-width Unicode stripping; `robots.txt` + per-domain pacing + anti-bot detection.

## CLI & MCP

```bash
uv run deepzero "Python asyncio gather return_exceptions" --max-pages 5 --depth 2
uv run deepzero "В каком году был создан Python и кто его автор?" --max-pages 5
uv run deepzero "python asyncio" --no-llm --max-pages 5
uv run deepzero "python asyncio" --json --max-pages 5
```

MCP server (`deepzero-mcp`) exposes `deep_search(query, seed_url=None, max_depth=3, max_pages=20)`:

```json
{
  "mcpServers": {
    "deepzero": {
      "command": "uv",
      "args": ["--directory", "C:/Users/novvi/.gemini/antigravity/scratch/deepzero", "run", "deepzero-mcp"],
      "env": {
        "DEEPZERO_LLM_PROVIDER": "ollama",
        "DEEPZERO_LLM_MODEL": "qwen3.5:4b",
        "DEEPZERO_LLM_BASE_URL": "http://localhost:11434"
      }
    }
  }
}
```
