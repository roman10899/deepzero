"""Unit tests for v0.6 fixes: PDF intent, deep crawl persistence, multi-domain stop, stale search cache, honest prompt."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from deepzero.cache import SQLiteCache
from deepzero.crawler import DeepZeroCrawler
from deepzero.extractor import SYSTEM_PROMPT
from deepzero.frontier import SemanticFrontier
from deepzero.models import CrawlConfig, LinkCandidate, PageResult, SeedResult
from deepzero.scorer import LocalScorer
from deepzero.search import is_html_url, query_requests_pdf, search_seeds


def test_query_requests_pdf_and_is_html_url() -> None:
    assert query_requests_pdf("attention paper pdf") is True
    assert query_requests_pdf("annual report filetype:pdf") is True
    assert query_requests_pdf("документация python пдф") is True
    assert query_requests_pdf("python asyncio gather") is False

    assert is_html_url("https://arxiv.org/pdf/1706.03762.pdf", allow_pdf=False) is False
    assert is_html_url("https://arxiv.org/pdf/1706.03762.pdf", allow_pdf=True) is True
    assert is_html_url("https://example.com/archive.zip", allow_pdf=True) is False


def test_frontier_keeps_pdf_only_when_enabled() -> None:
    f_no_pdf = SemanticFrontier(allow_pdf=False)
    assert f_no_pdf.push(LinkCandidate(url="https://example.com/guide.pdf", score=0.9, depth=0), is_seed=True) is False

    f_pdf = SemanticFrontier(allow_pdf=True)
    assert f_pdf.push(LinkCandidate(url="https://example.com/guide.pdf", score=0.9, depth=0), is_seed=True) is True


async def test_crawler_does_not_stop_after_two_stub_or_cached_pages_in_deep_mode() -> None:
    seeds = [
        SeedResult(url=f"https://site{i}.example.com/doc", score=1.0 - i * 0.01)
        for i in range(6)
    ]

    async def fake_fetch(url: str, depth: int = 0, need_links: bool = True) -> PageResult:
        # Short stub matching query words (like Scribd preview pages)
        text = "Python asyncio gather return_exceptions guide example summary." * 12
        return PageResult(url=url, status_code=200, title="Guide", clean_text=text, links=[], fetched_via="http")

    fake_fetcher = AsyncMock()
    fake_fetcher.allowed_origins = set()
    fake_fetcher.fetch = AsyncMock(side_effect=fake_fetch)

    config = CrawlConfig(query="Python asyncio gather return_exceptions", max_depth=2, max_pages=6)
    scorer = LocalScorer(chunk_threshold=0.2)

    crawler = DeepZeroCrawler(
        config=config,
        fetcher=fake_fetcher,
        scorer=scorer,
        allow_early_stop=False,
    )
    out = await crawler.run(seeds)
    assert out.stats.pages_visited == 6, f"Expected full 6-page crawl, got {out.stats.pages_visited}"


async def test_crawler_multi_seed_ignores_stub_pages_for_early_stop() -> None:
    seeds = [
        SeedResult(url=f"https://stub{i}.example.com/preview", score=1.0 - i * 0.01)
        for i in range(5)
    ]

    async def fake_fetch(url: str, depth: int = 0, need_links: bool = True) -> PageResult:
        # Tiny < 500 char stub page must NOT trigger early stop.
        return PageResult(
            url=url,
            status_code=200,
            title="Preview",
            clean_text="Python asyncio gather return_exceptions tutorial preview.",
            links=[],
            fetched_via="http",
        )

    fake_fetcher = AsyncMock()
    fake_fetcher.allowed_origins = set()
    fake_fetcher.fetch = AsyncMock(side_effect=fake_fetch)

    config = CrawlConfig(query="Python asyncio gather return_exceptions", max_depth=2, max_pages=5)
    scorer = LocalScorer(chunk_threshold=0.2)
    crawler = DeepZeroCrawler(
        config=config,
        fetcher=fake_fetcher,
        scorer=scorer,
        high_conf_score=0.2,
        high_conf_target=1,
        min_pages_before_stop=1,
        allow_early_stop=True,
    )
    out = await crawler.run(seeds)
    assert out.stats.pages_visited == 5


async def test_search_seeds_skips_stale_tiny_cache_and_honors_bypass(tmp_path) -> None:
    async with SQLiteCache(db_path=tmp_path / "search.db") as cache:
        await cache.set_search("tiny query", ["https://a.example.com/1", "https://b.example.com/2"])
        fresh = [
            SeedResult(url=f"https://fresh{i}.example.com/page", title=f"Doc {i}", snippet="relevant")
            for i in range(5)
        ]
        with (
            patch("deepzero.search._ddg_html_items", new=AsyncMock(return_value=fresh)),
            patch("deepzero.search._ddg_lite_items", new=AsyncMock(return_value=[])),
            patch("deepzero.search._ddgs_search_items_sync", return_value=[]),
            patch("deepzero.search._wiki_search_items", new=AsyncMock(return_value=[])),
            patch("deepzero.search._brave_html_fallback", new=AsyncMock(return_value=[])),
        ):
            results = await search_seeds("tiny query", max_results=8, cache=cache)
        assert len(results) == 5
        assert results[0].url.startswith("https://fresh")


def test_extractor_system_prompt_enforces_honesty_on_missing_target() -> None:
    assert "SPECIFIC request" in SYSTEM_PROMPT
    assert "NOT present" in SYSTEM_PROMPT


def test_frontier_blocks_share_intents_and_form_traps() -> None:
    from deepzero.frontier import is_trap_url

    assert is_trap_url("https://twitter.com/intent/tweet?text=hello") is True
    assert is_trap_url("https://x.com/intent/post?text=hello") is True
    assert is_trap_url("https://www.linkedin.com/shareArticle?mini=true&url=https://example.com") is True
    assert is_trap_url("https://www.facebook.com/sharer/sharer.php?u=https://example.com") is True
    assert is_trap_url("https://collegeadvisor.typeform.com/to/G7kq0B") is True
    assert is_trap_url("https://docs.python.org/3/library/asyncio.html") is False


def test_chat_repl_handles_slash_stop_and_unknown_command() -> None:
    from typer.testing import CliRunner
    from deepzero.cli import app

    runner = CliRunner()
    res = runner.invoke(app, ["chat", "--no-llm"], input="/bogus\n/stop\n")
    assert res.exit_code == 0, res.output
    assert "Unknown command:" in res.output
    assert "Searching seed URLs" not in res.output
    assert "Bye." in res.output
