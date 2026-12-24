"""MCP server exposing DeepZero's deep_search tool (mcp 2.x MCPServer API)."""

from __future__ import annotations

import asyncio
import os
import time
import warnings
from typing import Literal

warnings.filterwarnings("ignore", message=".*SOCKS support in urllib3.*")
warnings.filterwarnings("ignore", message=".*Proactor event loop does not implement.*")

from mcp.server.mcpserver import MCPServer

from deepzero.cache import SQLiteCache
from deepzero.crawler import DeepZeroCrawler
from deepzero.extractor import build_dedup_sources, extract_grounded_answer
from deepzero.fetcher import HybridFetcher
from deepzero.models import CrawlConfig, CrawlStats, ExtractedItem, FinalReport, SearchMode
from deepzero.scorer import LocalScorer
from deepzero.search import search_seeds

mcp = MCPServer("deepzero")


def format_report_markdown(report: FinalReport) -> str:
    """Format a FinalReport into clean Markdown with inline citations, dedup Sources, and guardrails."""
    summary_text, sources = (
        (report.summary, report.sources)
        if report.sources
        else build_dedup_sources(report.items, summary=report.summary)
    )
    source_id_by_url = {s.url: s.id for s in sources}

    lines = [
        "## Summary",
        "",
        summary_text,
        "",
    ]
    if report.items:
        lines.append("## Evidence & Citations")
        lines.append("")
        for idx, item in enumerate(report.items, start=1):
            status = "verified" if item.verified else "unverified"
            sid = source_id_by_url.get(item.source_url)
            cite = f" [{sid}]" if sid else ""
            lines.append(f"{idx}. **{item.claim}** ({status}){cite}")
            lines.append(f'   - Quote: "{item.evidence_quote}"')
        lines.append("")
    else:
        lines.append(
            "> **Guardrail:** Zero claims passed verbatim evidence verification. "
            "Do NOT extrapolate or fabricate facts beyond the sources below."
        )
        lines.append("")

    if sources:
        lines.append("## Sources")
        lines.append("")
        for s in sources:
            lines.append(f"[{s.id}] {s.url}")
        lines.append("")

    s = report.stats
    lines.append("## Stats")
    lines.append("")
    lines.append(
        f"sources_read: {s.pages_visited} | Cached: {s.pages_cached} | "
        f"Pruned: {s.links_pruned} | Browser fallbacks: {s.browser_fallbacks} | "
        f"Nav tokens: {s.nav_tokens} | Extract tokens: {s.extraction_tokens} | "
        f"Elapsed: {s.elapsed_sec:.2f}s"
    )
    return "\n".join(lines)


@mcp.tool()
async def deep_search(
    query: str,
    seed_url: str | None = None,
    max_depth: int = 3,
    max_pages: int = 20,
    mode: SearchMode = "web",
    timeout_sec: float | None = 45.0,
) -> str:
    """Navigate the web up to max_depth hops with zero LLM navigation tokens and return a grounded Markdown report."""
    t0 = time.perf_counter()
    provider_raw = os.getenv("DEEPZERO_LLM_PROVIDER", "ollama").lower()
    provider: Literal["ollama", "openai"] = "openai" if provider_raw == "openai" else "ollama"
    config = CrawlConfig(
        query=query,
        mode=mode,
        max_depth=max_depth,
        max_pages=max_pages,
        timeout_sec=timeout_sec,
        searxng_url=os.getenv("DEEPZERO_SEARXNG_URL") or None,
        llm_provider=provider,
        llm_model=os.getenv("DEEPZERO_LLM_MODEL", "qwen3.5:4b"),
        llm_base_url=os.getenv("DEEPZERO_LLM_BASE_URL", "http://localhost:11434"),
        llm_api_key=os.getenv("DEEPZERO_LLM_API_KEY") or None,
    )

    scorer = LocalScorer(chunk_threshold=config.chunk_threshold)
    async with SQLiteCache() as cache, HybridFetcher(
        cache=cache,
        use_playwright_fallback=config.use_playwright_fallback,
    ) as fetcher:
        if seed_url:
            seeds = [seed_url]
        else:
            await asyncio.to_thread(scorer.warmup, config.query)
            seeds = await search_seeds(
                config.query,
                max_results=12,
                searxng_url=config.searxng_url,
                cache=cache,
                scorer=scorer,
                mode=config.mode,
            )

        if not seeds:
            return format_report_markdown(
                FinalReport(
                    query=config.query,
                    summary="No seed URLs were found for this query.",
                    items=[],
                    stats=CrawlStats(elapsed_sec=round(time.perf_counter() - t0, 3)),
                )
            )

        crawler = DeepZeroCrawler(config=config, fetcher=fetcher, scorer=scorer)
        crawl_out = await crawler.run(seeds)

        stats = crawl_out.stats.model_copy()
        stats.nav_tokens = 0
        try:
            payload, extract_tokens = await extract_grounded_answer(config, crawl_out.chunks)
            summary = payload.summary
            items = payload.items
        except Exception as exc:
            extract_tokens = 0
            items = [
                ExtractedItem(
                    claim=ch.text[:280].strip(),
                    evidence_quote=ch.text[:280].strip(),
                    source_url=ch.url,
                    verified=True,
                )
                for ch in crawl_out.chunks
            ]
            summary = (
                f"LLM extraction unavailable ({type(exc).__name__}: {exc}). "
                f"Returning top {len(items)} locally ranked chunk(s)."
            )

        clean_summary, sources = build_dedup_sources(items, summary=summary)
        stats.extraction_tokens = extract_tokens
        stats.elapsed_sec = round(time.perf_counter() - t0, 3)

        report = FinalReport(
            query=config.query,
            summary=clean_summary,
            items=items,
            sources=sources,
            stats=stats,
        )
        await cache.save_history(config.query, report.model_dump_json(), mode=config.mode)
        return format_report_markdown(report)


def main() -> None:
    """Entry point for the deepzero-mcp stdio server."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
