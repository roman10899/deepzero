"""Phase 3 tests: frontier traps, branch decay, and multi-hop crawler integration."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

import pytest

from deepzero.crawler import DeepZeroCrawler
from deepzero.fetcher import HybridFetcher
from deepzero.frontier import SemanticFrontier, is_trap_url
from deepzero.models import CrawlConfig, LinkCandidate
from deepzero.scorer import LocalScorer


def test_is_trap_url_guards() -> None:
    # Bare calendar/date index is trapped, while real dated articles (/YYYY/MM/DD/slug) are kept!
    assert is_trap_url("https://example.com/blog/2026/04/12/") is True
    assert is_trap_url("https://example.com/blog/2026/04/12/post") is False
    assert is_trap_url("https://example.com/events/2026-04-12") is True
    assert is_trap_url("https://example.com/calendar/next") is True
    assert is_trap_url("https://example.com/search?a=1&b=2&c=3&d=4&e=5&f=6&g=7") is True
    assert is_trap_url("https://example.com/a/b/a/b") is True
    assert is_trap_url("https://example.com/docs/a/a") is True
    assert is_trap_url("https://en.wikipedia.org/wiki/Special:WhatLinksHere/Python") is True
    assert is_trap_url("https://en.wikipedia.org/wiki/Talk:Python") is True
    assert is_trap_url("https://en.wikipedia.org/wiki/Category:Programming_languages_created_in_1991") is True
    assert is_trap_url("https://en.wikipedia.org/w/index.php?action=info&title=Python") is True
    assert is_trap_url("https://example.com/login") is True
    assert is_trap_url("https://example.com/privacy-policy") is True
    assert is_trap_url("https://example.com/docs/pricing/enterprise") is False
    assert is_trap_url("https://example.com/items?cat=api&page=2") is False


def test_frontier_branch_decay_repivots_immediately() -> None:
    frontier = SemanticFrontier(max_depth=3, max_pages_per_domain=8)
    frontier.push(LinkCandidate(url="https://example.com/blog/posts/post-1", score=0.90, depth=1))
    frontier.push(LinkCandidate(url="https://example.com/blog/posts/post-2", score=0.88, depth=1))
    frontier.push(LinkCandidate(url="https://example.com/blog/posts/post-3", score=0.85, depth=1))
    frontier.push(LinkCandidate(url="https://example.com/docs/guide", score=0.70, depth=1))

    p1 = frontier.pop()
    assert p1 is not None and p1.url == "https://example.com/blog/posts/post-1"
    frontier.record_page_outcome(p1.url, relevant_chunks=0)

    p2 = frontier.pop()
    assert p2 is not None and p2.url == "https://example.com/blog/posts/post-2"
    penalty = frontier.record_page_outcome(p2.url, relevant_chunks=0)
    assert penalty == pytest.approx(0.25)

    # post-3 (0.85 - 0.25 = 0.60) should now fall behind /docs/guide (0.70).
    p3 = frontier.pop()
    assert p3 is not None and p3.url == "https://example.com/docs/guide"


def test_frontier_enforces_domain_limit_and_depth() -> None:
    frontier = SemanticFrontier(max_depth=2, max_pages_per_domain=2)
    assert frontier.push(LinkCandidate(url="https://a.com/1", score=0.9, depth=0)) is True
    assert frontier.push(LinkCandidate(url="https://a.com/2", score=0.8, depth=1)) is True
    assert frontier.push(LinkCandidate(url="https://a.com/3", score=0.7, depth=1)) is True
    assert frontier.push(LinkCandidate(url="https://a.com/deep", score=0.99, depth=3)) is False

    assert frontier.pop().url == "https://a.com/1"  # type: ignore[union-attr]
    assert frontier.pop().url == "https://a.com/2"  # type: ignore[union-attr]
    # Third URL on a.com must be skipped due to max_pages_per_domain=2.
    assert frontier.pop() is None
    assert frontier.links_pruned >= 2


def _build_mock_site() -> dict[str, str]:
    """Depth-3 site with 20 decoy links and 1 buried target page."""
    decoy_links = "\n".join(
        f'<li><a href="/lifestyle/item-{i}">Lifestyle photo gallery {i}</a> - Weekend travel diary {i}</li>'
        for i in range(20)
    )
    pages: dict[str, str] = {
        "/": f"""
        <html><head><title>Portal Home</title></head><body>
          <h1>Welcome Portal</h1>
          <p>Browse our latest lifestyle diaries, recipes, and technical architecture specifications.</p>
          <ul>
            {decoy_links}
            <li><a href="/engineering/benchmarks">Engineering Architecture & Benchmarks</a> - Deep technical specifications and latency limits</li>
          </ul>
        </body></html>
        """,
        "/engineering/benchmarks": """
        <html><head><title>Engineering Benchmarks</title></head><body>
          <h1>Engineering Benchmarks Index</h1>
          <p>Select a subsystem specification below to review detailed measurements and protocol documentation.</p>
          <ul>
            <li><a href="/lifestyle/item-0">Office snacks review</a></li>
            <li><a href="/engineering/benchmarks/quantum-codec">Quantum Codec Token Compression Spec</a> - Throughput, token efficiency, and exact compression ratio</li>
          </ul>
        </body></html>
        """,
        "/engineering/benchmarks/quantum-codec": """
        <html><head><title>Quantum Codec Spec</title></head><body>
          <h1>Quantum Codec Specification</h1>
          <p>This specification covers experimental codec builds and links to the final production audit report.</p>
          <ul>
            <li><a href="/lifestyle/item-1">Conference catering photos</a></li>
            <li><a href="/engineering/benchmarks/quantum-codec/final-audit">Quantum Codec Final Compression Ratio Audit</a> - Verified 94.2 percent token reduction result</li>
          </ul>
        </body></html>
        """,
        "/engineering/benchmarks/quantum-codec/final-audit": """
        <html><head><title>Final Audit Report</title></head><body>
          <article>
            <h1>Quantum Codec Final Compression Ratio Audit</h1>
            <p>In the final production audit of the Quantum Codec subsystem, engineers measured an exact
            compression ratio of 94.2 percent token reduction across 10,000 live web navigation traces.
            Peak CPU latency stayed at 118 milliseconds per batch with strictly zero LLM navigation tokens
            consumed during multi-hop link discovery and pruning.</p>
            <p>All benchmark measurements were independently replicated on standard laptop CPUs without GPU
            acceleration, confirming that Quantum Codec achieves 94.2 percent token reduction reliably.</p>
          </article>
        </body></html>
        """,
    }
    for i in range(20):
        pages[f"/lifestyle/item-{i}"] = (
            f"<html><head><title>Lifestyle {i}</title></head><body>"
            f"<article><h1>Weekend Travel Diary {i}</h1>"
            f"<p>We enjoyed sunny beaches, coffee shops, bakery pastries, and hiking trails during trip {i}. "
            f"Nothing related to codecs, benchmarks, or token compression appears on this page.</p></article>"
            f"</body></html>"
        )
    return pages


async def test_crawler_finds_buried_depth3_target_in_at_most_6_fetches() -> None:
    pages = _build_mock_site()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            html = pages.get(self.path)
            if html is None:
                self.send_response(404)
                self.end_headers()
                return
            encoded = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base_url = f"http://127.0.0.1:{port}"
        config = CrawlConfig(
            query="Quantum Codec compression ratio audit token reduction",
            max_depth=3,
            max_pages=12,
            max_pages_per_domain=12,
            chunk_threshold=0.52,
            use_playwright_fallback=False,
        )
        scorer = LocalScorer(chunk_threshold=config.chunk_threshold)
        scorer.warmup(config.query)

        async with HybridFetcher(cache=None, use_playwright_fallback=False) as fetcher:
            crawler = DeepZeroCrawler(config=config, fetcher=fetcher, scorer=scorer, concurrency=1)
            output = await crawler.run([f"{base_url}/"])

        target_url = f"{base_url}/engineering/benchmarks/quantum-codec/final-audit"
        assert target_url in output.visited_urls
        assert output.stats.pages_visited <= 6, (
            f"Expected <= 6 fetches, got {output.stats.pages_visited}: {output.visited_urls}"
        )
        assert output.stats.nav_tokens == 0
        assert any("94.2 percent token reduction" in c.text for c in output.chunks)
    finally:
        server.shutdown()
        server.server_close()
