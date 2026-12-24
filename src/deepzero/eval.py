"""Curated mini-eval benchmark suite (SimpleQA-lite style) for DeepZero."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

from deepzero.cache import SQLiteCache
from deepzero.crawler import DeepZeroCrawler
from deepzero.extractor import extract_grounded_answer
from deepzero.fetcher import HybridFetcher
from deepzero.models import CrawlConfig
from deepzero.scorer import LocalScorer


@dataclass(frozen=True)
class EvalCase:
    name: str
    query: str
    expected_keywords: tuple[str, ...]
    seed_url: str | None = None
    mode: str = "web"


@dataclass
class EvalResult:
    name: str
    passed: bool
    nav_tokens: int
    extract_tokens: int
    pages_visited: int
    chunks_found: int
    elapsed_sec: float
    note: str = ""


_OFFLINE_PAGES: dict[str, str] = {
    "/": """
    <html><head><title>Eval Portal</title></head><body>
      <h1>Research Portal</h1>
      <ul>
        <li><a href="/noise/cafeteria">Cafeteria Menu</a> - Today's soup and sandwiches</li>
        <li><a href="/noise/parking">Parking Pass Info</a> - Monthly garage fee</li>
        <li><a href="/docs/python">Python History & Releases</a> - Guido van Rossum, 1991 release</li>
        <li><a href="/docs/asyncio">Asyncio Gather Spec</a> - return_exceptions behavior</li>
        <li><a href="/docs/rust">Tokio vs Rayon</a> - spawn_blocking for CPU-bound work</li>
        <li><a href="/docs/postgres">PostgreSQL MVCC Vacuum</a> - freeze wraparound limit</li>
        <li><a href="/ru/gc">Сборка мусора в Python</a> - циклические ссылки и поколения GC</li>
      </ul>
    </body></html>
    """,
    "/noise/cafeteria": "<html><body><article><p>Today we serve tomato soup, grilled cheese, and apple pie.</p></article></body></html>",
    "/noise/parking": "<html><body><article><p>Employee garage permits cost $45 per month starting January.</p></article></body></html>",
    "/docs/python": (
        "<html><body><article><h1>Python History</h1>"
        "<p>Python was conceived by Guido van Rossum in December 1989 at CWI in the Netherlands "
        "and first released as Python 0.9.0 in 1991.</p></article></body></html>"
    ),
    "/docs/asyncio": (
        "<html><body><article><h1>asyncio.gather</h1>"
        "<p>When return_exceptions is True, asyncio.gather traps raised exceptions and returns "
        "them inside the results list instead of propagating them to the caller.</p></article></body></html>"
    ),
    "/docs/rust": (
        "<html><body><article><h1>Tokio spawn_blocking vs Rayon</h1>"
        "<p>Use tokio::task::spawn_blocking for occasional blocking IO or short CPU work, "
        "and Rayon for sustained data-parallel CPU-bound computation across worker threads.</p></article></body></html>"
    ),
    "/docs/postgres": (
        "<html><body><article><h1>PostgreSQL MVCC</h1>"
        "<p>Transaction ID wraparound occurs after about 2 billion transactions; autovacuum "
        "freezes old tuples using vacuum_freeze_min_age to prevent wraparound shutdown.</p></article></body></html>"
    ),
    "/ru/gc": (
        "<html><body><article><h1>Сборка мусора в Python</h1>"
        "<p>Python использует подсчёт ссылок и циклический сборщик мусора с тремя поколениями "
        "для освобождения циклических ссылок между объектами.</p></article></body></html>"
    ),
}

OFFLINE_CASES: list[EvalCase] = [
    EvalCase("en_python_creator", "Who created Python and when was 0.9.0 released?", ("guido", "1991")),
    EvalCase("en_asyncio_gather", "What does asyncio.gather return_exceptions=True do?", ("traps", "results list")),
    EvalCase("en_tokio_vs_rayon", "tokio spawn_blocking vs rayon CPU bound", ("rayon", "spawn_blocking")),
    EvalCase("en_postgres_mvcc", "PostgreSQL MVCC vacuum freeze wraparound limit", ("2 billion", "autovacuum")),
    EvalCase("ru_python_gc", "как работает сборщик мусора в python циклические ссылки", ("подсчёт ссылок", "тремя поколениями")),
    EvalCase("xling_ru_to_en", "Какой предел транзакций вызывает wraparound в PostgreSQL?", ("2 billion", "wraparound")),
]

LIVE_CASES: list[EvalCase] = [
    EvalCase("live_en_asyncio", "Python asyncio gather return_exceptions behavior", ("true", "exception"), mode="docs"),
    EvalCase("live_ru_python", "В каком году был создан Python и кто его автор?", ("1989", "россум"), mode="ru"),
]


async def run_offline_eval() -> list[EvalResult]:
    """Run deterministic local-server eval measuring zero-token navigation & chunk recall."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            html = _OFFLINE_PAGES.get(self.path)
            if html is None:
                self.send_response(404)
                self.end_headers()
                return
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}/"

    results: list[EvalResult] = []
    scorer = LocalScorer()
    try:
        async with HybridFetcher(cache=None, use_playwright_fallback=False) as fetcher:
            for case in OFFLINE_CASES:
                t0 = time.perf_counter()
                cfg = CrawlConfig(
                    query=case.query,
                    max_depth=2,
                    max_pages=4,
                    max_pages_per_domain=4,
                    use_playwright_fallback=False,
                    timeout_sec=15.0,
                )
                crawler = DeepZeroCrawler(config=cfg, fetcher=fetcher, scorer=scorer)
                out = await crawler.run([base])
                blob = " ".join(c.text.lower() for c in out.chunks)
                hit = all(kw.lower() in blob for kw in case.expected_keywords)
                results.append(
                    EvalResult(
                        name=case.name,
                        passed=hit and out.stats.nav_tokens == 0,
                        nav_tokens=out.stats.nav_tokens,
                        extract_tokens=0,
                        pages_visited=out.stats.pages_visited,
                        chunks_found=len(out.chunks),
                        elapsed_sec=round(time.perf_counter() - t0, 2),
                        note="OK" if hit else f"missing {case.expected_keywords}",
                    )
                )
    finally:
        server.shutdown()
        server.server_close()
    return results


async def run_live_eval(model: str = "qwen3.5:4b", base_url: str = "http://localhost:11434") -> list[EvalResult]:
    """Run live web + Ollama extraction eval against LIVE_CASES."""
    from deepzero.search import search_seeds

    results: list[EvalResult] = []
    scorer = LocalScorer()
    async with SQLiteCache() as cache, HybridFetcher(cache=cache) as fetcher:
        for case in LIVE_CASES:
            t0 = time.perf_counter()
            cfg = CrawlConfig(
                query=case.query,
                mode=case.mode,  # type: ignore[arg-type]
                max_depth=1,
                max_pages=4,
                timeout_sec=35.0,
                llm_model=model,
                llm_base_url=base_url,
            )
            seeds = await search_seeds(case.query, max_results=8, cache=cache, scorer=scorer, mode=cfg.mode)
            crawler = DeepZeroCrawler(config=cfg, fetcher=fetcher, scorer=scorer)
            out = await crawler.run(seeds)
            payload, ext_tok = await extract_grounded_answer(cfg, out.chunks)
            blob = (payload.summary + " " + " ".join(i.claim for i in payload.items)).lower()
            hit = all(kw.lower() in blob for kw in case.expected_keywords) and len(payload.items) > 0
            results.append(
                EvalResult(
                    name=case.name,
                    passed=hit and out.stats.nav_tokens == 0,
                    nav_tokens=out.stats.nav_tokens,
                    extract_tokens=ext_tok,
                    pages_visited=out.stats.pages_visited,
                    chunks_found=len(out.chunks),
                    elapsed_sec=round(time.perf_counter() - t0, 2),
                    note=f"{len(payload.items)} verified",
                )
            )
    return results
