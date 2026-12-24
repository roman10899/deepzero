"""Main async crawling orchestration engine for DeepZero."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from deepzero.cache import normalize_url
from deepzero.fetcher import HybridFetcher
from deepzero.frontier import SemanticFrontier
from deepzero.models import CrawlConfig, CrawlStats, LinkCandidate, ScoredChunk, SeedResult
from deepzero.scorer import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, LocalScorer
from deepzero.search import has_cyrillic
from deepzero.security import is_loopback_host, url_origin
from urllib.parse import urlparse


@dataclass
class CrawlEvent:
    """Progress event emitted for TUI or structured logging."""

    url: str
    parent_url: str
    depth: int
    status: Literal["hit", "miss", "error"]
    fetched_via: Literal["http", "browser", "cache"]
    title: str = ""
    link_score: float = 0.0
    top_chunk_score: float = 0.0
    chunks_found: int = 0
    error: str | None = None
    stats: CrawlStats = field(default_factory=CrawlStats)


@dataclass
class CrawlOutput:
    """Output returned by the zero-token crawler before optional LLM extraction."""

    chunks: list[ScoredChunk]
    stats: CrawlStats
    visited_urls: list[str]
    events: list[CrawlEvent]
    dropped: list[tuple[str, str]] = field(default_factory=list)


def _dedupe_top_chunks(chunks: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
    """Deduplicate chunks by normalized text while preserving highest score."""
    best_by_text: dict[str, ScoredChunk] = {}
    for chunk in chunks:
        key = " ".join(chunk.text.lower().split())[:240]
        existing = best_by_text.get(key)
        if existing is None or chunk.score > existing.score:
            best_by_text[key] = chunk
    ranked = sorted(best_by_text.values(), key=lambda c: c.score, reverse=True)
    return ranked[:top_k]


class DeepZeroCrawler:
    """Zero-LLM semantic best-first async web crawler."""

    def __init__(
        self,
        config: CrawlConfig,
        fetcher: HybridFetcher,
        scorer: LocalScorer | None = None,
        concurrency: int = 6,
        per_domain_concurrency: int = 2,
        high_conf_score: float = 0.84,
        high_conf_target: int = 3,
        min_pages_before_stop: int | None = None,
        allow_early_stop: bool = True,
        allow_pdf: bool = False,
        explore_ratio: float = 0.0,
        min_link_score: float | None = None,
        on_event: Callable[[CrawlEvent], None] | None = None,
    ) -> None:
        self.config = config
        self.fetcher = fetcher
        self.scorer = scorer or LocalScorer(chunk_threshold=config.chunk_threshold)
        self.concurrency = max(1, concurrency)
        self.per_domain_concurrency = max(1, per_domain_concurrency)
        self.high_conf_score = high_conf_score
        self.high_conf_target = max(1, high_conf_target)
        self.min_pages_before_stop = min_pages_before_stop
        self.allow_early_stop = allow_early_stop
        self.allow_pdf = allow_pdf
        self.explore_ratio = explore_ratio
        self.min_link_score = min_link_score
        self.on_event = on_event
        self._scorer_lock = asyncio.Lock()

    async def _score_links_async(
        self,
        candidates: list[LinkCandidate],
        branch_penalties: dict[str, float],
    ) -> list[LinkCandidate]:
        async with self._scorer_lock:
            return await asyncio.to_thread(
                self.scorer.score_links,
                self.config.query,
                candidates,
                branch_penalties,
            )

    async def _score_chunks_async(
        self,
        url: str,
        text: str,
        depth: int,
    ) -> list[ScoredChunk]:
        async with self._scorer_lock:
            return await asyncio.to_thread(
                self.scorer.extract_and_score_chunks,
                self.config.query,
                url,
                text,
                depth,
                DEFAULT_CHUNK_SIZE,
                DEFAULT_CHUNK_OVERLAP,
                self.config.chunk_threshold,
            )

    async def run(self, seed_urls: list[str] | list[SeedResult]) -> CrawlOutput:
        """Execute a bounded, zero-token semantic crawl starting from URLs or pre-ranked SeedResults."""
        t0 = time.perf_counter()
        normalized_seeds: list[SeedResult] = [
            s if isinstance(s, SeedResult) else SeedResult(url=s, score=1.0)
            for s in seed_urls
            if (isinstance(s, SeedResult) and s.url.strip()) or (isinstance(s, str) and s.strip())
        ]
        # Only allow loopback hosts if the user explicitly supplied them as seed URLs.
        for seed in normalized_seeds:
            if is_loopback_host(urlparse(seed.url).hostname):
                self.fetcher.allowed_origins.add(url_origin(seed.url))
        frontier = SemanticFrontier(
            max_depth=self.config.max_depth,
            max_pages_per_domain=self.config.max_pages_per_domain,
            allow_pdf=self.allow_pdf,
            explore_ratio=self.explore_ratio,
        )
        stats = CrawlStats(nav_tokens=0)
        all_chunks: list[ScoredChunk] = []
        high_conf_keys: set[str] = set()
        high_conf_domains: set[str] = set()
        min_pages = (
            self.min_pages_before_stop
            if self.min_pages_before_stop is not None
            else min(5, self.config.max_pages)
        )
        is_single_seed = len(normalized_seeds) == 1
        visited_urls: list[str] = []
        events: list[CrawlEvent] = []
        domain_sems: dict[str, asyncio.Semaphore] = defaultdict(
            lambda: asyncio.Semaphore(self.per_domain_concurrency)
        )

        # Push initial seed URLs at depth 0 preserving title, snippet, and hybrid pre-rank score.
        seed_candidates = [
            LinkCandidate(
                url=normalize_url(s.url),
                anchor_text=s.title,
                context_snippet=s.snippet,
                depth=0,
                parent_url="",
                score=s.score if s.score > 0 else 1.0,
            )
            for s in normalized_seeds
        ]
        frontier.push_many(seed_candidates, is_seed=True)

        # Pipeline Stage-2 reranker loading in a background thread while HTTP I/O runs.
        rerank_warmup_task: asyncio.Task[None] | None = None
        if self.scorer.rerank_model_name and self.scorer.rerank_model_name != self.scorer.model_name:
            rerank_warmup_task = asyncio.create_task(
                asyncio.to_thread(self.scorer.warmup_reranker)
            )

        async def _process_one(cand: LinkCandidate) -> tuple[LinkCandidate, CrawlEvent, list[ScoredChunk], list[LinkCandidate], int]:
            domain = normalize_url(cand.url).split("/")[2] if "://" in cand.url else ""
            try:
                async with domain_sems[domain]:
                    page = await asyncio.wait_for(
                        self.fetcher.fetch(
                            cand.url,
                            depth=cand.depth,
                            need_links=(cand.depth < self.config.max_depth),
                        ),
                        timeout=35.0,
                    )
            except TimeoutError:
                evt = CrawlEvent(
                    url=cand.url,
                    parent_url=cand.parent_url,
                    depth=cand.depth,
                    status="error",
                    fetched_via="http",
                    link_score=cand.score,
                    error="fetch_timeout_35s",
                )
                return cand, evt, [], [], 0

            if page.error is not None:
                evt = CrawlEvent(
                    url=page.url,
                    parent_url=cand.parent_url,
                    depth=cand.depth,
                    status="error",
                    fetched_via=page.fetched_via,
                    title=page.title,
                    link_score=cand.score,
                    error=page.error,
                )
                return cand, evt, [], [], 0

            chunks = await self._score_chunks_async(page.url, page.clean_text, depth=cand.depth)
            top_score = chunks[0].score if chunks else 0.0
            evt = CrawlEvent(
                url=page.url,
                parent_url=cand.parent_url,
                depth=cand.depth,
                status="hit" if chunks else "miss",
                fetched_via=page.fetched_via,
                title=page.title,
                link_score=cand.score,
                top_chunk_score=top_score,
                chunks_found=len(chunks),
            )
            return cand, evt, chunks, page.links, len(page.clean_text)

        pending: set[asyncio.Task] = set()
        pages_started = 0
        stop_early = False

        def _snapshot_stats() -> CrawlStats:
            stats.links_discovered = frontier.links_discovered
            stats.links_pruned = frontier.links_pruned
            stats.elapsed_sec = round(time.perf_counter() - t0, 3)
            return stats.model_copy()

        deadline = (t0 + self.config.timeout_sec) if self.config.timeout_sec else None

        while True:
            timed_out = deadline is not None and time.perf_counter() >= deadline
            if timed_out:
                stop_early = True

            while (
                not stop_early
                and len(pending) < self.concurrency
                and pages_started < self.config.max_pages
            ):
                nxt = frontier.pop()
                if nxt is None:
                    break
                pages_started += 1
                pending.add(asyncio.create_task(_process_one(nxt)))

            if not pending:
                break

            wait_timeout = max(0.05, deadline - time.perf_counter()) if deadline is not None else None
            done, pending = await asyncio.wait(
                pending,
                timeout=wait_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done and deadline is not None and time.perf_counter() >= deadline:
                stop_early = True
            for task in done:
                cand, evt, chunks, outbound, clean_len = task.result()
                stats.pages_visited += 1
                visited_urls.append(evt.url)
                if evt.fetched_via == "cache":
                    stats.pages_cached += 1
                elif evt.fetched_via == "browser":
                    stats.browser_fallbacks += 1

                if evt.status != "error":
                    frontier.record_page_outcome(evt.url, relevant_chunks=len(chunks))
                    if chunks:
                        all_chunks.extend(chunks)
                        dom = urlparse(evt.url).netloc.lower()
                        is_stub = clean_len < 500 and not (self.allow_pdf and evt.title == "PDF Document")
                        single_seed_thresh = min(self.high_conf_score, 0.78)
                        for ch in chunks:
                            if is_single_seed and ch.score >= single_seed_thresh:
                                high_conf_keys.add(" ".join(ch.text.lower().split())[:240])
                            if ch.score >= self.high_conf_score and not is_stub and dom:
                                high_conf_domains.add(dom)

                    if outbound and not stop_early and cand.depth < self.config.max_depth:
                        parent_host = urlparse(evt.url).netloc.lower()
                        parent_is_wiki = parent_host.endswith(".wikipedia.org")
                        query_is_ru = has_cyrillic(self.config.query)
                        eligible = []
                        for link in outbound:
                            if parent_is_wiki:
                                l_host = urlparse(link.url).netloc.lower()
                                if (
                                    l_host.endswith(".wikipedia.org")
                                    and l_host != parent_host
                                    and not (query_is_ru and l_host == "ru.wikipedia.org")
                                ):
                                    frontier.links_discovered += 1
                                    frontier.links_pruned += 1
                                    frontier._record_drop(link.url, "interwiki_mirror")
                                    frontier.seen_urls.add(normalize_url(link.url))
                                    continue
                            if frontier.can_visit_url(link.url, link.depth):
                                eligible.append(link)
                        if eligible:
                            scored_links = await self._score_links_async(
                                eligible, frontier.branch_penalties
                            )
                            kept = []
                            for sl in scored_links:
                                if self.min_link_score is None or sl.score >= self.min_link_score:
                                    kept.append(sl)
                                else:
                                    frontier.links_discovered += 1
                                    frontier.links_pruned += 1
                                    frontier.seen_urls.add(normalize_url(sl.url))
                            frontier.push_many(kept)

                evt.stats = _snapshot_stats()
                events.append(evt)
                if self.on_event is not None:
                    self.on_event(evt)

                if self.allow_early_stop:
                    if is_single_seed and len(high_conf_keys) >= 2:
                        stop_early = True
                    elif (
                        not is_single_seed
                        and stats.pages_visited >= min_pages
                        and len(high_conf_domains) >= self.high_conf_target
                    ):
                        stop_early = True

            if stop_early and pending:
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                pending.clear()
                break

        if rerank_warmup_task is not None and not rerank_warmup_task.done():
            await asyncio.gather(rerank_warmup_task, return_exceptions=True)

        final_stats = _snapshot_stats()
        final_stats.nav_tokens = 0
        # Pull a wider Stage-1 pool, then run Stage-2 contextual MiniLM-L12 rerank ONCE.
        candidate_pool = _dedupe_top_chunks(all_chunks, top_k=max(self.config.top_k_chunks * 3, 36))
        if len(candidate_pool) > 1:
            async with self._scorer_lock:
                top_chunks = await asyncio.to_thread(
                    self.scorer.rerank_chunks,
                    self.config.query,
                    candidate_pool,
                    self.config.top_k_chunks,
                )
        else:
            top_chunks = candidate_pool[: self.config.top_k_chunks]

        dropped_log: list[tuple[str, str]] = [
            (e.url, e.error or "error") for e in events if e.status == "error"
        ] + list(frontier.dropped_urls)

        return CrawlOutput(
            chunks=top_chunks,
            stats=final_stats,
            visited_urls=visited_urls,
            events=events,
            dropped=dropped_log[:80],
        )
