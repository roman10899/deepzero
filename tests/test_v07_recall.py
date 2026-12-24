"""Unit tests for v0.7 high-recall engine: noise-filter fixes, dated articles, UCB1, RM3, diversity cap, /dropped."""

from __future__ import annotations

from typer.testing import CliRunner

from deepzero.cli import app
from deepzero.extractor import select_and_cap_chunks
from deepzero.frontier import SemanticFrontier, is_trap_url
from deepzero.models import LinkCandidate, ScoredChunk, SeedResult
from deepzero.scorer import _is_noise_chunk, _is_noise_section_heading
from deepzero.search import rm3_expand_query


def test_scorer_preserves_isbn_doi_and_sources_sections() -> None:
    isbn_chunk = "50 Dartmouth Application Essays That Worked. Paperback, ISBN 979-8321616727, published by The Dartmouth."
    assert _is_noise_chunk(isbn_chunk) is False

    doi_chunk = "Vaswani et al. (2017) Attention Is All You Need, DOI: 10.48550/arXiv.1706.03762."
    assert _is_noise_chunk(doi_chunk) is False

    assert _is_noise_section_heading("Sources") is False
    assert _is_noise_section_heading("External links") is False
    assert _is_noise_section_heading("Further reading") is False
    assert _is_noise_section_heading("Footnotes") is True

    # Real Wikipedia stub marker still filtered out
    assert _is_noise_chunk("^ Jump up to: Smith, 2020. Archived from the original on May 1, 2021.") is True


def test_frontier_keeps_dated_articles_and_records_drops() -> None:
    assert is_trap_url("https://example.com/news/2025/05/12/new-release") is False
    assert is_trap_url("https://example.com/news/2025/05/12/") is True
    assert is_trap_url("https://example.com/calendar/2025") is True

    frontier = SemanticFrontier(max_depth=2, max_pages_per_domain=2, explore_ratio=0.33)
    frontier.push(LinkCandidate(url="https://twitter.com/intent/tweet?text=hi", score=0.9, depth=1))
    assert any(reason == "trap" for _, reason in frontier.dropped_urls)


def test_frontier_ucb1_explores_undervisited_domain() -> None:
    frontier = SemanticFrontier(max_depth=2, max_pages_per_domain=5, explore_ratio=0.5)
    frontier.push(LinkCandidate(url="https://big.com/1", score=0.95, depth=0), is_seed=True)
    frontier.push(LinkCandidate(url="https://big.com/2", score=0.90, depth=0), is_seed=True)
    frontier.push(LinkCandidate(url="https://big.com/3", score=0.88, depth=0), is_seed=True)
    frontier.push(LinkCandidate(url="https://niche.org/gold", score=0.78, depth=0), is_seed=True)

    popped = [frontier.pop().url for _ in range(4)]  # type: ignore[union-attr]
    # Because of UCB1 exploration, niche.org gets visited BEFORE exhausting all 3 big.com pages.
    assert popped.index("https://niche.org/gold") < 3


def test_select_and_cap_chunks_enforces_domain_diversity() -> None:
    chunks = [
        ScoredChunk(url=f"https://dominant.com/page-{i}", text=f"Unique fact number {i} about python asyncio gather {i * 17}.", score=0.95 - i * 0.01)
        for i in range(6)
    ] + [
        ScoredChunk(url="https://alt.org/guide", text="Independent benchmark on python asyncio task exceptions.", score=0.75),
        ScoredChunk(url="https://docs.example.io/ref", text="Official specification for return_exceptions semantics.", score=0.72),
    ]
    selected = select_and_cap_chunks(chunks, top_k=5, max_per_domain=2)
    doms = [c.url.split("/")[2] for c in selected]
    # Both diverse domains must be selected BEFORE overflow fills the 5th slot.
    assert "alt.org" in doms
    assert "docs.example.io" in doms
    assert doms.count("dominant.com") == 3
    selected_strict = select_and_cap_chunks(chunks, top_k=4, max_per_domain=2)
    assert [c.url.split("/")[2] for c in selected_strict].count("dominant.com") == 2


def test_rm3_expand_query_extracts_cooccurring_terms() -> None:
    seeds = [
        SeedResult(url="https://a.com", title="Attention Transformer Paper", snippet="Self-attention encoder decoder architecture."),
        SeedResult(url="https://b.com", title="Transformer Architecture Guide", snippet="Vaswani introduced multi-head transformer attention."),
        SeedResult(url="https://c.com", title="Understanding Transformer Models", snippet="Sequence modeling with transformer layers."),
    ]
    expanded = rm3_expand_query("attention paper", seeds, max_extra=2)
    assert expanded is not None
    assert "transformer" in expanded.lower()


def test_repl_dropped_command() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["chat", "--no-llm"], input="/dropped\n/stop\n")
    assert res.exit_code == 0, res.output
    assert "No dropped" in res.output
    assert "Bye." in res.output
