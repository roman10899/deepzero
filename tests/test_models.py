"""Tests for DeepZero Pydantic v2 data contracts."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from deepzero.models import (
    CrawlConfig,
    CrawlStats,
    ExtractedItem,
    ExtractionPayload,
    FinalReport,
    LinkCandidate,
    PageResult,
    ScoredChunk,
)


def test_crawl_config_defaults() -> None:
    cfg = CrawlConfig(query="deep web navigation benchmark")
    assert cfg.max_depth == 3
    assert cfg.max_pages == 25
    assert cfg.max_pages_per_domain == 8
    assert cfg.top_k_chunks == 12
    assert cfg.chunk_threshold == 0.52
    assert cfg.use_playwright_fallback is True
    assert cfg.searxng_url is None
    assert cfg.llm_provider == "ollama"
    assert cfg.llm_model == "qwen3.5:4b"
    assert cfg.llm_base_url == "http://localhost:11434"
    assert cfg.llm_api_key is None


def test_crawl_config_validation() -> None:
    with pytest.raises(ValidationError):
        CrawlConfig(query="")

    with pytest.raises(ValidationError):
        CrawlConfig(query="test", llm_provider="anthropic")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        CrawlConfig(query="test", max_pages=0)


def test_link_candidate_and_page_result_roundtrip() -> None:
    link = LinkCandidate(
        url="https://example.com/docs",
        anchor_text="Docs",
        context_snippet="Read the official Docs for setup details.",
        depth=1,
        parent_url="https://example.com",
    )
    assert link.score == 0.0

    page = PageResult(
        url="https://example.com",
        status_code=200,
        title="Example",
        clean_text="Hello world",
        links=[link],
        fetched_via="http",
    )
    assert page.error is None

    serialized = page.model_dump_json()
    restored = PageResult.model_validate_json(serialized)
    assert restored == page


def test_page_result_invalid_fetched_via() -> None:
    with pytest.raises(ValidationError):
        PageResult(url="https://example.com", status_code=200, fetched_via="ftp")  # type: ignore[arg-type]


def test_scored_chunk_and_final_report_roundtrip() -> None:
    chunk = ScoredChunk(
        url="https://example.com/post",
        text="DeepZero navigates with zero LLM tokens.",
        score=0.84,
        depth=2,
    )
    assert chunk.depth == 2

    item = ExtractedItem(
        claim="DeepZero uses zero LLM tokens for navigation.",
        evidence_quote="DeepZero navigates with zero LLM tokens.",
        source_url="https://example.com/post",
        verified=True,
    )
    stats = CrawlStats(
        pages_visited=4,
        pages_cached=1,
        links_discovered=20,
        links_pruned=12,
        browser_fallbacks=0,
        extraction_tokens=450,
        elapsed_sec=2.3,
    )
    assert stats.nav_tokens == 0

    report = FinalReport(
        query="How does DeepZero navigate?",
        summary="It navigates locally with zero LLM tokens.",
        items=[item],
        stats=stats,
    )
    raw = report.model_dump_json()
    assert FinalReport.model_validate_json(raw) == report


def test_extraction_payload_schema_is_flat_for_local_models() -> None:
    schema = ExtractionPayload.model_json_schema()
    schema_str = json.dumps(schema)
    assert "anyOf" not in schema_str
    assert "oneOf" not in schema_str
    assert set(schema["properties"].keys()) == {"summary", "items"}

    item_schema = schema["$defs"]["ExtractedItem"]
    assert set(item_schema["properties"].keys()) == {
        "claim",
        "evidence_quote",
        "source_url",
        "verified",
    }
