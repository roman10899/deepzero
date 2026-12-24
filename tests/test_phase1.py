"""Unit tests for Phase 1: search filtering, SQLite cache, and hybrid fetcher."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from deepzero.cache import SQLiteCache, normalize_url
from deepzero.fetcher import HybridFetcher, extract_links, needs_browser_fallback
from deepzero.models import LinkCandidate, PageResult
from deepzero.search import _simplify_query, _unwrap_ddg_url, is_html_url, search_seed_urls

STATIC_HTML = """
<!doctype html>
<html>
<head><title>DeepZero Docs</title></head>
<body>
  <article>
    <h1>DeepZero Architecture</h1>
    <p>DeepZero is an ultra-token-efficient deep web navigator built in Python.
    It prioritizes outbound links locally on CPU using FastEmbed ONNX embeddings
    combined with BM25 lexical matching, so navigation consumes strictly zero LLM tokens.
    At the end of the crawl, only the top-scoring text chunks are passed to a local
    or OpenAI-compatible language model in a single-shot extraction call with strict
    citation verification against the fetched chunk text.</p>
    <p>Read the <a href="/guide/scoring?utm_source=test">Scoring Guide</a> for details.</p>
    <p>Download <a href="/assets/paper.pdf">PDF Paper</a> or <a href="/img/arch.png">Diagram</a>.</p>
    <p>Contact via <a href="mailto:hi@example.com">Email</a>.</p>
  </article>
</body>
</html>
"""

SPA_SHELL_HTML = """
<!doctype html>
<html>
<head><title>SPA App</title></head>
<body>
  <div id="root"></div>
  <noscript>You need to enable JavaScript to run this app.</noscript>
</body>
</html>
"""

SPA_RENDERED_HTML = """
<!doctype html>
<html>
<head><title>SPA App Loaded</title></head>
<body>
  <main>
    <h1>Loaded SPA Article</h1>
    <p>This article was rendered dynamically by a single-page application framework
    after Playwright executed client-side JavaScript and waited for network idle.
    It contains plenty of meaningful content describing how DeepZero handles modern
    web applications cleanly without wasting LLM tokens during link navigation or
    page filtering, keeping total latency and cost near zero across multi-hop crawls.</p>
    <p>Explore the <a href="https://spa.example.com/details">Details Page</a>.</p>
  </main>
</body>
</html>
"""


def test_is_html_url_filters_binary_extensions() -> None:
    assert is_html_url("https://example.com/article") is True
    assert is_html_url("https://example.com/file.pdf") is False
    assert is_html_url("https://example.com/image.JPG") is False
    assert is_html_url("https://example.com/archive.zip") is False
    assert is_html_url("https://example.com/video.mp4") is False
    assert is_html_url("ftp://example.com/page") is False


def test_normalize_url_strips_tracking_and_fragments() -> None:
    raw = "HTTPS://Example.COM/docs/page/?utm_source=x&fbclid=123&a=1&ref=nav#section"
    assert normalize_url(raw) == "https://example.com/docs/page?a=1"


def test_extract_links_resolves_and_filters() -> None:
    links = extract_links(STATIC_HTML, "https://example.com/start/", depth=1)
    urls = [l.url for l in links]
    assert urls == ["https://example.com/guide/scoring"]
    assert links[0].anchor_text == "Scoring Guide"
    assert "Scoring Guide" in links[0].context_snippet
    assert len(links[0].context_snippet) <= 80
    assert links[0].depth == 1


def test_needs_browser_fallback_detects_spa_shell() -> None:
    assert needs_browser_fallback(SPA_SHELL_HTML, "") is True
    assert needs_browser_fallback(STATIC_HTML, "x" * 400) is False
    assert needs_browser_fallback('<div id="root"></div>', "x" * 500) is True
    # Short clean static HTML without scripts should NOT launch Playwright.
    assert needs_browser_fallback("<html><body><p>Example Domain</p></body></html>", "Example Domain") is False
    # Short page WITH script tag triggers SPA fallback.
    assert needs_browser_fallback('<html><body><script src="/app.js"></script><p>hi</p></body></html>', "hi") is True


async def test_search_seed_urls_ddgs_filters_non_html() -> None:
    fake_urls = [
        "https://example.com/one",
        "https://example.com/file.pdf",
        "https://example.com/pic.png",
        "https://example.com/one",
        "https://example.com/two",
    ]
    with (
        patch("deepzero.search._ddgs_search_sync", return_value=fake_urls),
        patch("deepzero.search._ddg_html_fallback", new=AsyncMock(return_value=[])),
    ):
        results = await search_seed_urls("deepzero", max_results=5)
    assert results == ["https://example.com/one", "https://example.com/two"]


async def test_search_seed_urls_searxng() -> None:
    with patch(
        "deepzero.search._searxng_search",
        new=AsyncMock(return_value=["https://a.example/page", "https://a.example/clip.mp4"]),
    ) as mock_searx:
        results = await search_seed_urls("test", max_results=5, searxng_url="http://localhost:8080")
    mock_searx.assert_awaited_once()
    assert results == ["https://a.example/page"]


def test_simplify_query_extracts_keywords_en_and_ru() -> None:
    assert _simplify_query("What year was Python created and who created it?") == "year python created"
    assert _simplify_query("Python asyncio gather return_exceptions behavior") == "python asyncio gather return_exceptions"
    assert _simplify_query("В каком году был создан Python и кто его автор?") == "году создан python автор"


async def test_search_seed_urls_filters_wiki_meta_pages() -> None:
    fake_urls = [
        "https://en.wikipedia.org/wiki/Special:WhatLinksHere/Python",
        "https://en.wikipedia.org/wiki/Talk:Python",
        "https://en.wikipedia.org/w/index.php?action=info&title=Python",
        "https://en.wikipedia.org/wiki/Python_(programming_language)",
    ]
    with (
        patch("deepzero.search._ddgs_search_sync", return_value=fake_urls),
        patch("deepzero.search._ddg_html_fallback", new=AsyncMock(return_value=[])),
    ):
        results = await search_seed_urls("python", max_results=5)
    assert results == ["https://en.wikipedia.org/wiki/Python_(programming_language)"]


async def test_ddgs_retries_with_simplified_query_on_empty() -> None:
    calls: list[str] = []

    class FakeDDGS:
        def __enter__(self) -> FakeDDGS:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def text(self, query: str, region: str = "us-en", max_results: int = 10) -> list[dict[str, str]]:
            calls.append(query)
            if query == "python asyncio":
                return [{"href": "https://docs.python.org/3/library/asyncio.html"}]
            from ddgs.exceptions import DDGSException

            raise DDGSException("No results found.")

    with (
        patch("deepzero.search.DDGS", return_value=FakeDDGS()),
        patch("deepzero.search._ddg_html_fallback", new=AsyncMock(return_value=[])),
    ):
        results = await search_seed_urls("Python asyncio tutorial official docs", max_results=5)

    assert len(calls) >= 2
    assert results == ["https://docs.python.org/3/library/asyncio.html"]


def test_unwrap_ddg_url_decodes_redirect() -> None:
    raw = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2Flibrary%2Fasyncio.html&rut=abc"
    assert _unwrap_ddg_url(raw) == "https://docs.python.org/3/library/asyncio.html"
    assert _unwrap_ddg_url("https://example.com/direct") == "https://example.com/direct"


async def test_search_uses_ddg_html_fallback_when_ddgs_empty() -> None:
    with (
        patch("deepzero.search._ddgs_search_sync", return_value=[]),
        patch(
            "deepzero.search._ddg_html_fallback",
            new=AsyncMock(
                return_value=[
                    "https://docs.python.org/3/library/asyncio.html",
                    "https://realpython.com/async-io-python/",
                    "https://example.com/file.pdf",
                ]
            ),
        ) as mock_fb,
    ):
        results = await search_seed_urls("Python asyncio tutorial", max_results=5)
    mock_fb.assert_awaited_once()
    assert results == [
        "https://docs.python.org/3/library/asyncio.html",
        "https://realpython.com/async-io-python/",
    ]


async def test_sqlite_cache_roundtrip_and_ttl(tmp_path: Path) -> None:
    db_path = tmp_path / "cache.db"
    async with SQLiteCache(db_path=db_path, ttl_seconds=60) as cache:
        page = PageResult(
            url="https://example.com/docs/?utm_campaign=abc",
            status_code=200,
            title="Docs",
            clean_text="Cached content",
            links=[LinkCandidate(url="https://example.com/next", anchor_text="Next", depth=1)],
            fetched_via="http",
        )
        await cache.set(page)
        hit = await cache.get("https://example.com/docs")
        assert hit is not None
        assert hit.fetched_via == "cache"
        assert hit.clean_text == "Cached content"
        assert len(hit.links) == 1

    async with SQLiteCache(db_path=db_path, ttl_seconds=-1) as expired_cache:
        assert await expired_cache.get("https://example.com/docs") is None


async def test_fetcher_static_and_cache_hit(tmp_path: Path) -> None:
    async with SQLiteCache(db_path=tmp_path / "cache.db") as cache:
        async with HybridFetcher(cache=cache, use_playwright_fallback=True) as fetcher:
            with patch.object(
                fetcher,
                "_fetch_http",
                new=AsyncMock(return_value=(200, "https://example.com/static", STATIC_HTML, None)),
            ) as mock_http:
                first = await fetcher.fetch("https://example.com/static", depth=0)
                second = await fetcher.fetch("https://example.com/static", depth=0)

            assert mock_http.await_count == 1
            assert first.fetched_via == "http"
            assert first.error is None
            assert "DeepZero" in first.clean_text
            assert len(first.links) == 1
            assert second.fetched_via == "cache"
            assert second.clean_text == first.clean_text


async def test_fetcher_spa_triggers_playwright_fallback(tmp_path: Path) -> None:
    async with SQLiteCache(db_path=tmp_path / "cache.db") as cache:
        async with HybridFetcher(cache=cache, use_playwright_fallback=True) as fetcher:
            with (
                patch.object(
                    fetcher,
                    "_fetch_http",
                    new=AsyncMock(return_value=(200, "https://spa.example.com/", SPA_SHELL_HTML, None)),
                ),
                patch.object(
                    fetcher,
                    "_fetch_browser",
                    new=AsyncMock(return_value=(SPA_RENDERED_HTML, None)),
                ) as mock_browser,
            ):
                page = await fetcher.fetch("https://spa.example.com/", depth=0)

            mock_browser.assert_awaited_once()
            assert page.fetched_via == "browser"
            assert page.error is None
            assert "Loaded SPA Article" in page.clean_text
            assert [l.url for l in page.links] == ["https://spa.example.com/details"]


async def test_fetcher_reports_http_errors_cleanly(tmp_path: Path) -> None:
    async with SQLiteCache(db_path=tmp_path / "cache.db") as cache:
        async with HybridFetcher(cache=cache, use_playwright_fallback=False) as fetcher:
            with patch.object(
                fetcher,
                "_fetch_http",
                new=AsyncMock(return_value=(404, "https://example.com/missing", "", "http_status_404")),
            ):
                page = await fetcher.fetch("https://example.com/missing")
            assert page.status_code == 404
            assert page.error == "http_status_404"
            assert await cache.get("https://example.com/missing") is None
