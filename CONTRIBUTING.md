# Contributing to DeepZero

Thanks for your interest in DeepZero! Contributions are welcome — especially around retrieval recall, public API fast-paths, cross-platform installer fixes, and MCP ergonomics.

## Core Invariants

Every pull request must preserve these guarantees:

1. **Zero LLM tokens for navigation (`nav_tokens == 0`).** Link prioritization, pruning, and chunk scoring run strictly on CPU (`FastEmbed` + `BM25`).
2. **Single-shot extraction.** At most one LLM call at the end with compact, deduplicated chunks.
3. **Programmatic citation verification.** Every extracted claim must carry a `source_url` and an `evidence_quote` whose normalized substring (25+ chars) exists in the fetched chunk.
4. **Zero paid API keys required.** Free defaults must work out of the box.
5. **Polite & safe crawling.** Respect SSRF/DNS blocking, prompt-injection sanitization, `robots.txt`, and per-domain pacing. Never bypass CAPTCHAs or anti-bot challenges.

## Local Setup

```bash
uv sync
uv run pytest -q
uv run deepzero eval
```

## Opening a PR

1. Branch from `main`.
2. Add or update unit tests in `tests/` (mock external HTTP/LLM calls).
3. Ensure `uv run pytest -q` and `uv run deepzero eval` pass locally.
4. Keep changes focused and document user-facing updates in `CHANGELOG.md`.
