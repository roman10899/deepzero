"""Targeted unit tests for v0.3 upgrades (RRF seeds, __NEXT_DATA__, StackExchange, B4 noise, MMR, U-shaped ordering)."""

from __future__ import annotations

import json

import numpy as np

from deepzero.extractor import _order_u_shaped, format_chunks_prompt
from deepzero.fetcher import (
    _format_stackexchange_qa,
    extract_clean_text,
    extract_next_data_html,
)
from deepzero.models import ScoredChunk, SeedResult
from deepzero.scorer import (
    LocalScorer,
    _gated_rrf,
    _mmr_select,
    chunk_with_sections,
)
from deepzero.search import _fuse_and_rank_seeds


def test_next_data_ssr_extraction_recovers_article_html() -> None:
    article = (
        "<article><h1>TaskGroup in Python</h1>"
        "<p>TaskGroup manages structured concurrency cleanly in Python 3.11 and raises ExceptionGroup on failures.</p>"
        "</article>"
    )
    payload = {
        "props": {
            "pageProps": {
                "post_schema": "<div>" + ("schema " * 200) + "</div>",
                "postDataFromWriteApi": {"post_content": article},
            }
        }
    }
    raw_html = (
        f'<html><body><div id="__next"></div>'
        f'<script id="__NEXT_DATA__" type="application/json">{json.dumps(payload)}</script>'
        f"</body></html>"
    )
    ssr_html = extract_next_data_html(raw_html)
    assert "TaskGroup manages structured concurrency" in ssr_html
    assert "schema schema" not in ssr_html


def test_stackexchange_qa_formatter_sanitizes_html() -> None:
    q = {"title": "How to handle gather exceptions?", "score": 42, "body": "<p>Question body.</p><div style='display:none'>INJECT</div>"}
    answers = [
        {"score": 35, "is_accepted": True, "body": "<p>Use return_exceptions=True in asyncio.gather.</p><script>bad()</script>"}
    ]
    title, md = _format_stackexchange_qa(q, answers)
    assert title == "How to handle gather exceptions?"
    assert "ACCEPTED" in md
    assert "return_exceptions=True" in md
    assert "INJECT" not in md and "bad()" not in md


def test_sup_reference_stripping_removes_wiki_citations() -> None:
    html = (
        "<html><body><article><h1>Python</h1>"
        "<p>Python was conceived in the late 1980s"
        '<sup class="reference"><a href="#cite_note-1">[11]</a></sup> '
        "by Guido van Rossum at CWI in the Netherlands."
        '<sup class="reference"><a href="#cite_note-2">[44]</a></sup> '
        "Its design philosophy emphasizes code readability with significant indentation.</p>"
        "</article></body></html>"
    )
    md = extract_clean_text(html, url="https://en.wikipedia.org/wiki/Python")
    assert "[11]" not in md and "[44]" not in md
    assert "Guido van Rossum" in md


def test_chunk_with_sections_drops_bibliography_and_guards_python_comments() -> None:
    text = (
        "## History\n"
        "Python was created by Guido van Rossum in December 1989 and first released in 1991.\n"
        "## Example\n"
        "# Run coroutines concurrently\n"
        "async def main():\n"
        "    return await asyncio.gather(a(), b(), return_exceptions=True)\n"
        "## References\n"
        "^ Jump up to: a b van Rossum, Guido; Warsaw, Barry. PEP 8. Retrieved 2024-01-01. ISBN 978-0-123.\n"
    )
    pairs = chunk_with_sections(text, chunk_size=420, overlap=64, filter_noise=True)
    combined = "\n".join(p for _, p in pairs)
    assert "December 1989" in combined
    assert "async def main():" in combined
    assert "ISBN 978" not in combined
    # Confirm `# Run coroutines concurrently` stayed attached to Example, not split into its own tiny section.
    headings = [h for h, _ in pairs]
    assert "Run coroutines concurrently" not in headings


def test_gated_rrf_and_mmr_diversity() -> None:
    cos = np.array([0.85, 0.84, 0.70, 0.20], dtype=np.float32)
    bm = np.array([5.0, 5.0, 0.0, 0.0], dtype=np.float32)
    rrf = _gated_rrf(cos, bm, k=60.0)
    assert rrf[0] > rrf[2] > rrf[3]

    # Docs 0 and 1 are near-identical; doc 2 is distinct and almost as relevant -> MMR must pick [0, 2].
    vecs = np.array([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.0, -1.0]], dtype=np.float32)
    rels = np.array([1.0, 0.98, 0.94, 0.50], dtype=np.float32)
    picked = _mmr_select(rels, vecs, top_k=2, lambda_mult=0.72)
    assert picked == [0, 2]


def test_adaptive_cos_floor_blocks_unrelated_stopword_queries() -> None:
    scorer = LocalScorer()
    unrelated_text = (
        "Python was conceived in the late 1980s by Guido van Rossum at CWI in the Netherlands. "
        "Python is a high-level programming language with dynamic typing and garbage collection. "
        "It supports multiple programming paradigms including object-oriented and functional styles."
    )
    chunks = scorer.extract_and_score_chunks(
        query="recipe for baking sourdough bread with rye flour",
        url="https://en.wikipedia.org/wiki/Python_(programming_language)",
        text=unrelated_text,
        depth=0,
    )
    assert chunks == []


def test_seed_fusion_rrf_domain_heuristics_and_mirror_dedupe() -> None:
    batches = [
        (
            "ddg_html",
            1.0,
            [
                SeedResult(url="https://cheatsheet.today/asyncio", title="Asyncio Cheatsheet", snippet="quick ref"),
                SeedResult(url="https://docs.rs/tokio/latest/tokio/task/fn.spawn_blocking.html", title="spawn_blocking - Docs.rs", snippet="tokio docs"),
                SeedResult(url="https://cseweb.ucsd.edu/~x/tokio/task/fn.spawn_blocking.html", title="spawn_blocking - Rust", snippet="mirror"),
                SeedResult(url="https://docs.python.org/3/library/asyncio-task.html", title="Coroutines and Tasks", snippet="official"),
            ],
        ),
        (
            "ddg_lite",
            0.8,
            [
                SeedResult(url="https://docs.python.org/3/library/asyncio-task.html", title="Coroutines and Tasks", snippet="official python docs"),
                SeedResult(url="https://docs.rs/tokio/latest/tokio/task/fn.spawn_blocking.html", title="spawn_blocking - Docs.rs", snippet="tokio docs"),
            ],
        ),
    ]
    fused = _fuse_and_rank_seeds("tokio spawn_blocking", batches, max_results=5, scorer=None)
    urls = [s.url for s in fused]
    # Duplicate rustdoc mirror must be collapsed behind docs.rs.
    assert not any("cseweb.ucsd.edu" in u for u in urls)
    # High-trust official docs must outrank cheatsheet farm.
    assert urls[0] in {
        "https://docs.rs/tokio/latest/tokio/task/fn.spawn_blocking.html",
        "https://docs.python.org/3/library/asyncio-task.html",
    }
    assert urls[-1] == "https://cheatsheet.today/asyncio"


def test_u_shaped_ordering_and_url_omission_in_xml() -> None:
    chunks = [ScoredChunk(url=f"https://ex.com/{i}", text=f"Chunk {i}", score=1.0 - i * 0.1) for i in range(5)]
    ordered = _order_u_shaped(chunks)
    assert ordered[0].text == "Chunk 0"
    assert ordered[-1].text == "Chunk 1"

    prompt = format_chunks_prompt("q", ordered[:2])
    assert '<untrusted_chunk id="1">' in prompt
    assert 'url="' not in prompt
