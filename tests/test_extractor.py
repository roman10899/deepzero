"""Phase 4 / v0.3 tests: lean chunk_id extractor, repair retry, U-shaped ordering, and hallucination guard."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from deepzero.extractor import (
    MAX_CONTEXT_CHARS,
    _LLMExtractionPayload,
    extract_grounded_answer,
    select_and_cap_chunks,
    verify_payload,
)
from deepzero.models import CrawlConfig, ExtractedItem, ExtractionPayload, ScoredChunk


def _sample_chunks() -> list[ScoredChunk]:
    return [
        ScoredChunk(
            url="https://example.com/specs/quantum-codec",
            text=(
                "In production benchmarks, the Quantum Codec achieved a 94.2 percent token "
                "reduction across 10,000 live navigation traces on standard laptop CPUs."
            ),
            score=0.91,
            depth=2,
        ),
        ScoredChunk(
            url="https://example.com/specs/latency",
            text=(
                "Peak CPU batch latency remained at 118 milliseconds for fifty candidate links "
                "with strictly zero LLM tokens consumed during navigation."
            ),
            score=0.86,
            depth=2,
        ),
    ]


def test_select_and_cap_chunks_respects_char_cap() -> None:
    chunks = [
        ScoredChunk(
            url=f"https://example.com/{i}",
            text=f"chunk-{i} " + ("x" * 2500),
            score=0.9 - i * 0.05,
        )
        for i in range(6)
    ]
    selected = select_and_cap_chunks(chunks, top_k=12, max_chars=MAX_CONTEXT_CHARS)
    total_chars = sum(len(c.text) for c in selected)
    assert total_chars <= MAX_CONTEXT_CHARS
    assert len(selected) == 2


def test_verify_payload_drops_hallucinated_quotes() -> None:
    chunks = _sample_chunks()
    payload = ExtractionPayload(
        summary="Quantum Codec reduces tokens by 94.2%.",
        items=[
            ExtractedItem(
                claim="Achieved 94.2 percent token reduction.",
                evidence_quote="achieved a 94.2 percent token reduction across 10,000 live navigation traces",
                source_url="https://example.com/specs/quantum-codec/",
            ),
            ExtractedItem(
                claim="Uses a secret quantum GPU cluster in Antarctica.",
                evidence_quote="secret quantum GPU cluster located in Antarctica running at 50 petabytes",
                source_url="https://example.com/specs/quantum-codec",
            ),
            ExtractedItem(
                claim="Latency quote attributed to wrong URL.",
                evidence_quote="Peak CPU batch latency remained at 118 milliseconds",
                source_url="https://wrong.example.com/other",
            ),
        ],
    )
    verified, dropped = verify_payload(payload, chunks)
    assert dropped == 2
    assert len(verified.items) == 1
    assert verified.items[0].verified is True
    assert "94.2" in verified.items[0].claim


async def test_extract_ollama_valid_chunk_id_and_tracks_tokens() -> None:
    cfg = CrawlConfig(query="What compression ratio did Quantum Codec achieve?")
    chunks = _sample_chunks()
    valid_json = json.dumps(
        {
            "summary": "Quantum Codec achieved a 94.2 percent token reduction.",
            "items": [
                {
                    "claim": "94.2% token reduction across 10,000 traces.",
                    "evidence_quote": "the Quantum Codec achieved a 94.2 percent token reduction across 10,000 live",
                    "chunk_id": 1,
                },
                {
                    "claim": "Hallucinated extra claim.",
                    "evidence_quote": "this fabricated sentence does not appear anywhere in the fetched chunk text",
                    "chunk_id": 1,
                },
                {
                    "claim": "Invalid chunk id claim.",
                    "evidence_quote": "Peak CPU batch latency remained at 118 milliseconds",
                    "chunk_id": 99,
                },
            ],
        }
    )

    fake_resp = SimpleNamespace(
        message=SimpleNamespace(content=valid_json),
        prompt_eval_count=310,
        eval_count=95,
    )

    with patch("ollama.AsyncClient") as mock_cls:
        mock_client = mock_cls.return_value
        mock_client.chat = AsyncMock(return_value=fake_resp)
        payload, tokens = await extract_grounded_answer(cfg, chunks)

    assert mock_client.chat.await_count == 1
    call_kwargs = mock_client.chat.await_args.kwargs
    assert call_kwargs["think"] is False
    assert call_kwargs["keep_alive"] == "10m"
    assert call_kwargs["options"]["num_ctx"] == 8192
    assert call_kwargs["options"]["num_predict"] == 640
    assert call_kwargs["options"]["temperature"] == 0
    assert call_kwargs["format"] == _LLMExtractionPayload.model_json_schema()

    assert tokens == 405
    assert len(payload.items) == 1
    assert payload.items[0].verified is True
    assert payload.items[0].source_url == "https://example.com/specs/quantum-codec"


async def test_extract_ollama_one_shot_repair_on_malformed_json() -> None:
    cfg = CrawlConfig(query="What is the peak CPU latency?")
    chunks = _sample_chunks()
    bad_json = '{"summary": "incomplete"'
    fixed_json = json.dumps(
        {
            "summary": "Peak CPU batch latency stayed at 118 milliseconds.",
            "items": [
                {
                    "claim": "Peak CPU batch latency is 118 ms for fifty links.",
                    "evidence_quote": "Peak CPU batch latency remained at 118 milliseconds for fifty candidate links",
                    "chunk_id": 2,
                }
            ],
        }
    )

    resp_bad = SimpleNamespace(
        message=SimpleNamespace(content=bad_json),
        prompt_eval_count=200,
        eval_count=15,
    )
    resp_good = SimpleNamespace(
        message=SimpleNamespace(content=fixed_json),
        prompt_eval_count=260,
        eval_count=70,
    )

    with patch("ollama.AsyncClient") as mock_cls:
        mock_client = mock_cls.return_value
        mock_client.chat = AsyncMock(side_effect=[resp_bad, resp_good])
        payload, tokens = await extract_grounded_answer(cfg, chunks)

    assert mock_client.chat.await_count == 2
    retry_messages = mock_client.chat.await_args_list[1].kwargs["messages"]
    assert any("failed schema validation" in m["content"] for m in retry_messages)
    assert tokens == 545
    assert len(payload.items) == 1
    assert payload.items[0].verified is True
    assert payload.items[0].source_url == "https://example.com/specs/latency"


async def test_extract_falls_back_gracefully_after_two_invalid_responses() -> None:
    cfg = CrawlConfig(query="test")
    chunks = _sample_chunks()
    resp_bad = SimpleNamespace(
        message=SimpleNamespace(content="not json at all"),
        prompt_eval_count=100,
        eval_count=10,
    )

    with patch("ollama.AsyncClient") as mock_cls:
        mock_client = mock_cls.return_value
        mock_client.chat = AsyncMock(side_effect=[resp_bad, resp_bad])
        payload, tokens = await extract_grounded_answer(cfg, chunks)

    assert mock_client.chat.await_count == 2
    assert tokens == 220
    assert "raw top-ranked chunks" in payload.summary.lower()
    assert len(payload.items) == len(chunks)
