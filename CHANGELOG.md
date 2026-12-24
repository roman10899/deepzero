# Changelog

All notable changes to DeepZero are documented here.

## [0.7.0] - 2026-12-24
### Added
- Expanded keyless search indexes: OpenAlex, OpenLibrary, Marginalia + zero-LLM RM3 pseudo-relevance feedback.
- UCB1 exploration in `SemanticFrontier` (`explore_ratio=0.18` in `/deep`).
- Per-domain diversity cap inside `select_and_cap_chunks`, `/dropped` REPL command, `--show-dropped` CLI flag, and `Other relevant pages found` panel.
- Foreign-language Wikipedia interwiki mirror guard.

### Fixed
- Preserved `ISBN`/`DOI`/`ISSN`/`OCLC` chunks and `Sources`/`External links`/`Further reading` sections.
- Stopped trapping real dated articles (`/YYYY/MM/DD/slug`).

### Removed
- Removed MCP server (`mcp_server.py`, `deepzero-mcp`, `mcp` dependency) to keep DeepZero strictly a lean CLI/REPL tool.

## [0.5.0] - 2026-12-24
### Changed
- **Terminal-first UX:** removed the Web UI (`webapp.py`, `up` command, `web_pid`/`web_port`) to keep DeepZero lean and focused on CLI & MCP.
- Zero-arg `dz` now launches the interactive REPL (`chat`), keeping `LocalScorer` + Ollama warm in memory.
- Graceful automatic fallback to zero-LLM ranked chunks when Ollama is missing or unreachable.
- Rich clickable hyperlinks (`[link=...]`) in CLI reports.

### Added
- Presets: `dz fast` (zero-LLM, `depth=1`, `6` pages), `dz deep` (`depth=3`, `15` pages, `60s`), `dz stop`.
- REPL slash commands: `/fast`, `/deep`, `/mode`, `/llm on|off`, `/history`, `/status`, `/help`.
- Cross-platform installers (`install.ps1` / `install.sh` with `--skip-chromium` / `-SkipChromium`) and `dz.sh` wrapper.
- CLI test suite (`tests/test_v05_cli.py`, **67 passed** total).

## [0.4.0]
### Added
- Focus Modes (`web|docs|code|academic|ru`) with official arXiv Atom API (`academic`) and GitHub Repo Search API (`code`).
- Non-LLM comparison fan-out (`A vs B` / `A против B`) fused via RRF.
- Inline `[1]` citations with deduplicated `Sources` list (and duplicate cluster `[1][2][1]` cleanup).
- Global crawl time budget (`--timeout-sec`), persistent SQLite history, SimpleQA-lite `deepzero eval` suite, and MCP guardrails.

## [0.3.0]
### Added
- Two-stage local CPU scoring: `minishlab/potion-multilingual-128M` (**4.84 ms** / 50 links) + `MiniLM-L12` gated RRF (`k=60`) + MMR (`lambda=0.72`).
- Public JSON API fast-paths (StackExchange v2.3, Wikipedia Action API, GitHub README API) and `__NEXT_DATA__` SSR recovery.
- Lean `chunk_id` extraction schema (RU decode **−50%**, RU prompt **−28%**), XML prompt-injection fencing, SSRF/DNS guards.
- Cyrillic-aware multi-provider search (`ddgs`, `ddg_lite`, Wikipedia search API) with mirror deduplication.

## [0.1.0]–[0.2.0]
- Initial zero-LLM Best-First crawler, SQLite cache, `curl_cffi` + Playwright fallback, grounded quote verification, Typer/Rich CLI, and FastMCP server.
