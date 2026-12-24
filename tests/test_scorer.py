"""Tests for Phase 2: zero-token FastEmbed (E5) + BM25 scorer."""

from __future__ import annotations

import time

import pytest

from deepzero.models import LinkCandidate
from deepzero.scorer import LocalScorer, chunk_text, url_branch_key


@pytest.fixture(scope="module")
def scorer() -> LocalScorer:
    s = LocalScorer()
    s.warmup("warmup query")
    return s


def test_chunk_text_overlap_and_bounds() -> None:
    text = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    # Adjacent chunks should share overlapping trailing/leading words.
    assert any(w in chunks[1] for w in chunks[0].split()[-5:])


def test_url_branch_key_extracts_first_two_segments() -> None:
    assert url_branch_key("https://example.com/docs/api/v2/auth") == "example.com/docs/api"
    assert url_branch_key("https://example.com/pricing") == "example.com/pricing"
    assert url_branch_key("https://example.com/") == "example.com"


def test_score_links_english_ranks_relevant_above_noise(scorer: LocalScorer) -> None:
    candidates = [
        LinkCandidate(
            url="https://example.com/login",
            anchor_text="Sign in",
            context_snippet="Access your account login page",
            depth=1,
        ),
        LinkCandidate(
            url="https://example.com/legal/privacy",
            anchor_text="Privacy Policy",
            context_snippet="Cookies and GDPR compliance notice",
            depth=1,
        ),
        LinkCandidate(
            url="https://example.com/docs/pricing/enterprise",
            anchor_text="Enterprise API Pricing Limits",
            context_snippet="Rate limits and token pricing per million tokens for enterprise plans",
            depth=1,
        ),
        LinkCandidate(
            url="https://example.com/blog/company-picnic",
            anchor_text="Summer Picnic Photos",
            context_snippet="Team barbecue and outdoor games",
            depth=1,
        ),
    ]
    ranked = scorer.score_links("enterprise API rate limits and pricing", candidates)
    assert ranked[0].url == "https://example.com/docs/pricing/enterprise"
    assert ranked[0].score > ranked[-1].score

    # Applying a branch penalty should lower the penalized link's score by 0.25.
    penalized = scorer.score_links(
        "enterprise API rate limits and pricing",
        candidates,
        branch_penalties={"example.com/docs/pricing": 0.25},
    )
    orig_score = next(c.score for c in ranked if c.url == "https://example.com/docs/pricing/enterprise")
    pen_score = next(c.score for c in penalized if c.url == "https://example.com/docs/pricing/enterprise")
    assert pen_score == pytest.approx(orig_score - 0.25, abs=1e-4)


def test_score_links_russian_ranks_relevant_above_noise(scorer: LocalScorer) -> None:
    candidates = [
        LinkCandidate(
            url="https://example.ru/auth/login",
            anchor_text="Войти",
            context_snippet="Вход в личный кабинет пользователя",
            depth=1,
        ),
        LinkCandidate(
            url="https://example.ru/docs/tariffs",
            anchor_text="Тарифы и лимиты API",
            context_snippet="Стоимость запросов и ограничения скорости для корпоративных клиентов",
            depth=1,
        ),
        LinkCandidate(
            url="https://example.ru/privacy",
            anchor_text="Политика конфиденциальности",
            context_snippet="Обработка персональных данных и файлы cookie",
            depth=1,
        ),
    ]
    ranked = scorer.score_links("тарифы и ограничения скорости API", candidates)
    assert ranked[0].url == "https://example.ru/docs/tariffs"
    assert ranked[0].score > ranked[1].score


def test_extract_and_score_chunks_filters_noise(scorer: LocalScorer) -> None:
    text = (
        "Cookie banner settings allow you to reject optional marketing trackers across our website. "
        "Please visit the privacy center if you would like to update your newsletter preferences. "
        * 5
        + " DeepZero runs local multilingual embeddings on CPU via FastEmbed ONNX runtime to score "
        "every candidate link and text chunk locally without spending a single LLM navigation token. "
        "Combined with BM25 lexical matching, DeepZero achieves fast bilingual routing. "
        * 4
    )
    chunks = scorer.extract_and_score_chunks(
        query="How does DeepZero score links locally on CPU?",
        url="https://example.com/arch",
        text=text,
        depth=1,
        chunk_size=400,
        overlap=50,
    )
    assert len(chunks) >= 1
    assert "FastEmbed" in chunks[0].text
    assert chunks[0].score >= scorer.chunk_threshold


def test_score_50_links_latency_under_300ms(scorer: LocalScorer) -> None:
    candidates = [
        LinkCandidate(
            url=f"https://example.com/section/{i}/item-{i}",
            anchor_text=f"Documentation topic {i}",
            context_snippet=f"Technical reference details about subsystem number {i} and usage.",
            depth=i % 3,
        )
        for i in range(50)
    ]
    candidates[37] = LinkCandidate(
        url="https://example.com/docs/onnx-latency",
        anchor_text="ONNX CPU Latency Benchmark",
        context_snippet="Measuring FastEmbed ONNX inference speed for 50 links on CPU",
        depth=1,
    )

    t0 = time.perf_counter()
    ranked = scorer.score_links("FastEmbed ONNX CPU latency benchmark", candidates)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    assert ranked[0].url == "https://example.com/docs/onnx-latency"
    assert elapsed_ms < 300.0, f"Expected < 300ms for 50 links, got {elapsed_ms:.1f}ms"
