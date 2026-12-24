"""Unit tests for DeepZero v0.4 features: Focus Modes, A vs B fan-out, inline citations, history, timeout, and eval."""

from __future__ import annotations

from pathlib import Path

from deepzero.cache import SQLiteCache
from deepzero.eval import run_offline_eval
from deepzero.extractor import build_dedup_sources
from deepzero.mcp_server import format_report_markdown
from deepzero.models import CrawlStats, ExtractedItem, FinalReport
from deepzero.search import _domain_adjustment, expand_comparison_queries


def test_expand_comparison_queries_en_and_ru() -> None:
    assert expand_comparison_queries("tokio spawn_blocking vs rayon") == ["tokio spawn_blocking", "rayon"]
    assert expand_comparison_queries("SQLite против PostgreSQL") == ["sqlite", "postgresql"]
    assert expand_comparison_queries("What year was Python created?") == []


def test_domain_adjustment_focus_modes() -> None:
    assert _domain_adjustment("https://arxiv.org/abs/2401.00001", mode="academic") > _domain_adjustment(
        "https://arxiv.org/abs/2401.00001", mode="web"
    )
    assert _domain_adjustment("https://github.com/python/cpython", mode="code") > _domain_adjustment(
        "https://github.com/python/cpython", mode="web"
    )
    assert _domain_adjustment("https://habr.com/ru/articles/123/", mode="ru") > _domain_adjustment(
        "https://habr.com/ru/articles/123/", mode="web"
    )


def test_build_dedup_sources_and_inline_citation_remapping() -> None:
    items = [
        ExtractedItem(claim="Fact A", evidence_quote="quote a", source_url="https://docs.python.org/a", verified=True),
        ExtractedItem(claim="Fact B", evidence_quote="quote b", source_url="https://example.com/b", verified=True),
        ExtractedItem(claim="Fact C", evidence_quote="quote c", source_url="https://docs.python.org/a/", verified=True),
    ]
    chunk_url_map = {1: "https://docs.python.org/a", 2: "https://docs.python.org/a/", 3: "https://example.com/b"}
    summary, sources = build_dedup_sources(
        items,
        summary="Python does X [1][3][2], while B does Z [3].",
        chunk_url_map=chunk_url_map,
    )
    assert len(sources) == 2
    assert sources[0].id == 1 and sources[0].url == "https://docs.python.org/a"
    assert sources[1].id == 2 and sources[1].url == "https://example.com/b"
    assert "[1][2]" in summary
    assert "[1][2][1]" not in summary
    assert "[3]" not in summary


def test_mcp_markdown_includes_sources_read_and_empty_guardrail() -> None:
    empty = FinalReport(
        query="unknown",
        summary="Nothing found.",
        items=[],
        stats=CrawlStats(pages_visited=3, nav_tokens=0, extraction_tokens=0, elapsed_sec=1.2),
    )
    md = format_report_markdown(empty)
    assert "sources_read: 3" in md
    assert "Guardrail:" in md


async def test_sqlite_history_persistence(tmp_path: Path) -> None:
    async with SQLiteCache(db_path=tmp_path / "hist.db") as cache:
        report = FinalReport(query="test query", summary="ok", items=[], stats=CrawlStats())
        row_id = await cache.save_history("test query", report.model_dump_json(), mode="docs")
        assert row_id >= 1
        rows = await cache.list_history(limit=5)
        assert len(rows) == 1
        assert rows[0]["mode"] == "docs"
        assert rows[0]["query"] == "test query"
        st = await cache.stats()
        assert st["history"] == 1
        await cache.clear_history()
        assert await cache.list_history(limit=5) == []


async def test_offline_eval_suite_passes() -> None:
    results = await run_offline_eval()
    assert len(results) == 6
    passed = [r for r in results if r.passed]
    assert len(passed) == len(results), f"Failed eval cases: {[r for r in results if not r.passed]}"
    assert all(r.nav_tokens == 0 for r in results)
