"""Pydantic v2 data contracts and configuration models for DeepZero."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SearchMode = Literal["web", "docs", "code", "academic", "ru"]


class CrawlConfig(BaseModel):
    """Configuration for a DeepZero crawl and extraction run."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, description="Natural-language search query.")
    mode: SearchMode = Field(default="web", description="Focus mode shaping providers and domain weights.")
    max_depth: int = Field(default=3, ge=0, le=10)
    max_pages: int = Field(default=25, ge=1, le=500)
    max_pages_per_domain: int = Field(default=8, ge=1, le=200)
    top_k_chunks: int = Field(default=12, ge=1, le=100)
    chunk_threshold: float = Field(default=0.52, ge=0.0, le=1.0)
    timeout_sec: float | None = Field(default=None, ge=1.0, le=600.0)
    use_playwright_fallback: bool = True
    searxng_url: str | None = None
    llm_provider: Literal["ollama", "openai"] = "ollama"
    llm_model: str = "qwen3.5:4b"
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: str | None = None


class SeedResult(BaseModel):
    """Search engine seed URL carrying title, snippet, and hybrid pre-rank score."""

    url: str
    title: str = ""
    snippet: str = ""
    score: float = 0.0
    providers: list[str] = Field(default_factory=list)


class SourceRef(BaseModel):
    """Deduplicated numbered citation source displayed in FinalReport."""

    id: int = Field(..., ge=1)
    url: str
    title: str = ""


class LinkCandidate(BaseModel):
    """Discovered outbound link with local scoring context."""

    url: str
    anchor_text: str = ""
    context_snippet: str = ""
    depth: int = Field(default=0, ge=0)
    parent_url: str = ""
    score: float = 0.0


class PageResult(BaseModel):
    """Fetched and parsed web page result."""

    url: str
    status_code: int = 0
    title: str = ""
    clean_text: str = ""
    links: list[LinkCandidate] = Field(default_factory=list)
    fetched_via: Literal["http", "browser", "cache"] = "http"
    error: str | None = None


class ScoredChunk(BaseModel):
    """Text chunk scored locally against the crawl query."""

    url: str
    text: str
    score: float
    depth: int = Field(default=0, ge=0)


class ExtractedItem(BaseModel):
    """Single grounded claim extracted from a fetched chunk."""

    claim: str = Field(..., description="Concise factual claim answering the query.")
    evidence_quote: str = Field(
        ...,
        description="Verbatim quote copied directly from the source chunk supporting the claim.",
    )
    source_url: str = Field(..., description="Exact URL of the chunk containing evidence_quote.")
    verified: bool = Field(
        default=False,
        description="Programmatically set to true after verifying evidence_quote against chunk text.",
    )


class ExtractionPayload(BaseModel):
    """Flat structured output schema for single-shot LLM extraction."""

    summary: str = Field(..., description="Concise answer grounded only in the provided chunks.")
    items: list[ExtractedItem] = Field(
        default_factory=list,
        description="List of factual claims with verbatim evidence quotes and source URLs.",
    )


class CrawlStats(BaseModel):
    """Operational and token-usage metrics for a crawl run."""

    pages_visited: int = 0
    pages_cached: int = 0
    links_discovered: int = 0
    links_pruned: int = 0
    browser_fallbacks: int = 0
    nav_tokens: int = 0
    extraction_tokens: int = 0
    elapsed_sec: float = 0.0


class FinalReport(BaseModel):
    """Final grounded report returned by DeepZero."""

    query: str
    summary: str
    items: list[ExtractedItem] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    stats: CrawlStats = Field(default_factory=CrawlStats)
