"""Two-stage zero-token local scorer: Potion-128M (~2-5ms) + B4 noise filter + Section injection + MiniLM-L12 gated RRF + MMR."""

from __future__ import annotations

import re
import threading
from collections.abc import Sequence
from urllib.parse import urlparse

import numpy as np
from rank_bm25 import BM25Okapi

from deepzero.models import LinkCandidate, ScoredChunk

DEFAULT_EMBED_MODEL = "minishlab/potion-multilingual-128M"
DEFAULT_RERANK_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Measured optimal on 20 real+synthetic EN/RU queries (R@3=0.95, R@6=1.00, MRR=0.877, N@6=0.00).
DEFAULT_CHUNK_SIZE = 420
DEFAULT_CHUNK_OVERLAP = 64

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_NOISE_SECTION_RE = re.compile(
    r"^(?:references|bibliography|further\s+reading|external\s+links|see\s+also|notes|"
    r"footnotes|citations|works\s+cited|sources|acknowledgements|"
    r"примечания|литература|ссылки|см\.?\s*также|источники|библиография|"
    r"внешние\s+ссылки|дополнительное\s+чтение|сноски)$",
    re.IGNORECASE,
)

_CITATION_MARKER_RE = re.compile(
    r"(?:[\^↑]\s*[a-zа-я\"']|jump\s+up\s+to:|перейти\s+к:|retrieved\s+\w+\s+\d{1,2},?\s+\d{4}|"
    r"дата\s+обращения|archived\s+from\s+the\s+original|архивировано|\bisbn\b|\bdoi:\s*10\.|"
    r"\bissn\b|\boclc\b|\bbibcode\b|\(ed\.\)|\(eds\.\))",
    re.IGNORECASE,
)
_AUTHOR_YEAR_RE = re.compile(r"[A-ZА-ЯЁ][a-zа-яё\-]+,\s+[A-ZА-ЯЁ][a-zа-яё.\-]+;.*\b(19|20)\d{2}\b")
_PYTHON_CODE_LINE_RE = re.compile(
    r"^\s*(?:def |async def |class |import |from |await |return |print\(|if |for |while |try:|except|with )"
)


def tokenize(text: str) -> list[str]:
    """Unicode-aware lowercase tokenizer supporting English and Russian text."""
    return _TOKEN_RE.findall(text.lower())


def url_path_tokens(url: str) -> str:
    """Convert URL path and query terms into space-separated tokens for scoring."""
    parsed = urlparse(url)
    raw = f"{parsed.path} {parsed.query}"
    return " ".join(tokenize(raw))


def url_branch_key(url: str) -> str:
    """Return canonical branch decay key: (domain, first_two_path_segments)."""
    parsed = urlparse(url)
    domain = parsed.netloc.lower()
    segments = [seg for seg in parsed.path.split("/") if seg][:2]
    if segments:
        return f"{domain}/{'/'.join(segments)}"
    return domain


def _is_noise_section_heading(heading: str) -> bool:
    clean = re.sub(r"^#{1,6}\s+", "", heading).strip()
    clean = re.sub(r"\s*\[(?:edit|править).*?\]\s*$", "", clean, flags=re.IGNORECASE).strip()
    return bool(_NOISE_SECTION_RE.match(clean))


def _is_noise_chunk(text: str) -> bool:
    """Filter bibliography/reference/citation/stub chunks before scoring (B4)."""
    stripped = text.strip()
    if len(stripped) < 35:
        return True
    hits = len(_CITATION_MARKER_RE.findall(stripped))
    if hits >= 2:
        return True
    if hits >= 1 and (len(stripped) < 220 or stripped.startswith(("^", "↑"))):
        return True
    if _AUTHOR_YEAR_RE.search(stripped) and stripped.count(";") >= 1:
        return True
    return False


def _split_long_block(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split an oversized block on whitespace boundaries with clean word-boundary overlap."""
    step_overlap = max(0, min(overlap, chunk_size - 1))
    chunks: list[str] = []
    start = 0
    total = len(text)
    while start < total:
        end = min(start + chunk_size, total)
        if end < total:
            ws_pos = text.rfind(" ", start + int(chunk_size * 0.72), end)
            if ws_pos > start:
                end = ws_pos
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= total:
            break
        next_start = max(end - step_overlap, start + 1)
        if next_start < total and text[next_start] != " " and text[next_start - 1] != " ":
            ws_next = text.find(" ", next_start)
            if ws_next != -1 and ws_next < end:
                next_start = ws_next + 1
        start = next_start
    return chunks


def _pack_section_lines(lines: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Pack lines/sentences cleanly inside chunk_size with word-boundary overlap."""
    chunks: list[str] = []
    buf = ""

    def _overlap_tail(s: str) -> str:
        if overlap <= 0 or not s:
            return ""
        tail = s[-overlap:]
        if " " in tail:
            tail = tail.split(" ", 1)[1].strip()
        return tail.strip()

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if len(line) > chunk_size:
            if buf:
                chunks.append(buf)
                buf = ""
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(line) if s.strip()]
            sub = ""
            for sent in sentences:
                if len(sent) > chunk_size:
                    if sub:
                        chunks.append(sub)
                        sub = ""
                    chunks.extend(_split_long_block(sent, chunk_size, overlap))
                elif not sub:
                    sub = sent
                elif len(sub) + 1 + len(sent) <= chunk_size:
                    sub = f"{sub} {sent}"
                else:
                    chunks.append(sub)
                    tail = _overlap_tail(sub)
                    sub = f"{tail} {sent}" if (tail and len(tail) + 1 + len(sent) <= chunk_size) else sent
            if sub:
                chunks.append(sub)
            continue

        if not buf:
            buf = line
        elif len(buf) + 1 + len(line) <= chunk_size:
            buf = f"{buf}\n{line}"
        else:
            chunks.append(buf)
            tail = _overlap_tail(buf)
            buf = f"{tail}\n{line}" if (tail and len(tail) + 1 + len(line) <= chunk_size and "\n" not in tail) else line

    if buf:
        chunks.append(buf)
    return chunks


def _extract_sections(text: str, drop_noise_sections: bool = True) -> list[tuple[str, list[str]]]:
    """Split single-\\n or multi-\\n Markdown into (section_heading, body_lines) tuples.

    Guards against Python `# comment` lines being misclassified as Markdown headings.
    """
    raw_lines = text.splitlines()
    if not raw_lines:
        return []

    sections: list[tuple[str, list[str]]] = []
    cur_heading = ""
    cur_lines: list[str] = []

    def _flush() -> None:
        if cur_lines and not (drop_noise_sections and cur_heading and _is_noise_section_heading(cur_heading)):
            sections.append((cur_heading, list(cur_lines)))

    n = len(raw_lines)
    for i, raw in enumerate(raw_lines):
        line = re.sub(r"[ \t]+", " ", raw).strip()
        if not line:
            continue

        is_heading = False
        heading_text = line

        if re.match(r"^#{1,6}\s+\S", line):
            # Only single `# ` collides with Python comments inside unfenced code blocks.
            # `##`..`######` are always real Markdown headings even right after a code snippet.
            prev_line = raw_lines[i - 1] if i > 0 else ""
            next_line = raw_lines[i + 1] if i + 1 < n else ""
            if line.startswith("# ") and (
                raw.startswith("    ")
                or _PYTHON_CODE_LINE_RE.match(next_line)
                or _PYTHON_CODE_LINE_RE.match(prev_line)
            ):
                is_heading = False
            else:
                is_heading = True
                heading_text = re.sub(r"^#{1,6}\s+", "", line).strip()
        elif _is_noise_section_heading(line) and len(line) <= 40:
            is_heading = True
            heading_text = line
        elif (
            i + 1 < n
            and re.match(r"^\\?\[(?:edit|править)\\?\]$", raw_lines[i + 1].strip(), re.I)
            and len(line) <= 80
        ):
            is_heading = True
            heading_text = line
        elif line.endswith("?") and 10 <= len(line) <= 110 and not line.startswith(("-", "*", "•")):
            is_heading = True
            heading_text = line

        if re.match(r"^\\?\[(?:edit|править)\\?\]$", line, re.I):
            continue

        if is_heading:
            _flush()
            cur_heading = heading_text
            cur_lines = []
        else:
            cur_lines.append(line)

    _flush()
    return sections


def chunk_with_sections(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    filter_noise: bool = True,
) -> list[tuple[str, str]]:
    """Return list of (section_heading, clean_chunk_text) pairs."""
    raw = text.strip()
    if not raw:
        return []
    if "\n" not in raw:
        cleaned = re.sub(r"\s+", " ", raw).strip()
        pieces = [cleaned] if len(cleaned) <= chunk_size else _split_long_block(cleaned, chunk_size, overlap)
        return [("", p) for p in pieces if (not filter_noise or not _is_noise_chunk(p))]

    out: list[tuple[str, str]] = []
    for heading, lines in _extract_sections(raw, drop_noise_sections=filter_noise):
        pieces = _pack_section_lines(lines, chunk_size=chunk_size, overlap=overlap)
        for p in pieces:
            if filter_noise and _is_noise_chunk(p):
                continue
            out.append((heading, p))
    return out


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into heading- and sentence-aware overlapping chunks."""
    return [piece for _, piece in chunk_with_sections(text, chunk_size=chunk_size, overlap=overlap, filter_noise=False)]


def _cosine_similarities(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a 1D query vector and 2D document matrix."""
    q_norm = np.linalg.norm(query_vec)
    d_norms = np.linalg.norm(doc_vecs, axis=1)
    denom = q_norm * d_norms
    sims = np.zeros(doc_vecs.shape[0], dtype=np.float32)
    valid = denom > 1e-12
    sims[valid] = (doc_vecs[valid] @ query_vec) / denom[valid]
    return sims


def _raw_bm25(query_tokens: list[str], doc_texts: Sequence[str]) -> np.ndarray:
    n = len(doc_texts)
    if n == 0 or not query_tokens:
        return np.zeros(n, dtype=np.float32)
    corpus_tokens = [tokenize(t) for t in doc_texts]
    if all(len(toks) == 0 for toks in corpus_tokens):
        return np.zeros(n, dtype=np.float32)
    bm25 = BM25Okapi(corpus_tokens)
    return np.maximum(np.asarray(bm25.get_scores(query_tokens), dtype=np.float32), 0.0)


def _normalized_bm25(query_tokens: list[str], doc_texts: Sequence[str]) -> np.ndarray:
    """Compute non-negative max-normalized BM25Okapi scores in [0, 1]."""
    raw = _raw_bm25(query_tokens, doc_texts)
    max_score = float(raw.max()) if raw.size else 0.0
    if max_score > 1e-12:
        return raw / max_score
    corpus_tokens = [tokenize(t) for t in doc_texts]
    if not query_tokens:
        return np.zeros(len(doc_texts), dtype=np.float32)
    q_set = set(query_tokens)
    return np.array(
        [len(q_set.intersection(toks)) / len(q_set) for toks in corpus_tokens],
        dtype=np.float32,
    )


def _gated_rrf(cos_scores: np.ndarray, bm25_raw: np.ndarray, k: float = 60.0) -> np.ndarray:
    """Reciprocal Rank Fusion (k=60) gating out zero-BM25 ties (B1 winner)."""
    n = len(cos_scores)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    cos_order = np.argsort(-cos_scores)
    bm_order = np.argsort(-bm25_raw)
    rrf = np.zeros(n, dtype=np.float32)
    for rank, idx in enumerate(cos_order, start=1):
        rrf[idx] += 1.0 / (k + rank)
    for rank, idx in enumerate(bm_order, start=1):
        if bm25_raw[idx] > 1e-12:
            rrf[idx] += 1.0 / (k + rank)
    return rrf


def _mmr_select(
    rel_scores: np.ndarray,
    doc_vecs: np.ndarray,
    top_k: int,
    lambda_mult: float = 0.72,
) -> list[int]:
    """Maximal Marginal Relevance (MMR) selection for diverse high-precision top-K chunks (B3)."""
    n = len(rel_scores)
    if n <= 1:
        return list(range(n))
    k = min(top_k, n)

    norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    normed = np.divide(doc_vecs, np.maximum(norms, 1e-12))
    sim_matrix = normed @ normed.T

    r_min, r_max = float(rel_scores.min()), float(rel_scores.max())
    norm_rel = (rel_scores - r_min) / (r_max - r_min) if (r_max - r_min) > 1e-12 else np.ones(n, dtype=np.float32)

    selected: list[int] = [int(np.argmax(norm_rel))]
    remaining = set(range(n)) - set(selected)
    while len(selected) < k and remaining:
        best_idx = -1
        best_val = -1e9
        for idx in remaining:
            max_sim = max(float(sim_matrix[idx, s]) for s in selected)
            mmr = lambda_mult * float(norm_rel[idx]) - (1.0 - lambda_mult) * max_sim
            if mmr > best_val:
                best_val = mmr
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)
    return selected


class LocalScorer:
    """Two-stage CPU-only scorer: Potion-128M (~2-5ms) + MiniLM-L12 gated RRF + MMR."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBED_MODEL,
        chunk_threshold: float = 0.52,
        rerank_model_name: str | None = DEFAULT_RERANK_MODEL,
    ) -> None:
        self.model_name = model_name
        self.chunk_threshold = chunk_threshold
        self.rerank_model_name = rerank_model_name
        self._model = None
        self._rerank_model = None
        self._model_lock = threading.Lock()
        self._rerank_lock = threading.Lock()
        self._cached_query: str | None = None
        self._cached_query_vec: np.ndarray | None = None
        self._cached_rerank_query: str | None = None
        self._cached_rerank_query_vec: np.ndarray | None = None

    @property
    def is_e5(self) -> bool:
        return "e5" in self.model_name.lower()

    def _get_model(self):
        with self._model_lock:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(model_name=self.model_name, cuda=False)
            return self._model

    def _format_query(self, query: str) -> str:
        return f"query: {query}" if self.is_e5 else query

    def _format_passage(self, text: str) -> str:
        return f"passage: {text}" if self.is_e5 else text

    def _embed_query(self, query: str) -> np.ndarray:
        if self._cached_query == query and self._cached_query_vec is not None:
            return self._cached_query_vec
        model = self._get_model()
        vec = np.asarray(next(iter(model.embed([self._format_query(query)]))), dtype=np.float32)
        self._cached_query = query
        self._cached_query_vec = vec
        return vec

    def _embed_passages_sorted(self, texts: Sequence[str]) -> np.ndarray:
        n = len(texts)
        if n == 0:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._get_model()
        formatted = [self._format_passage(t) for t in texts]
        order = sorted(range(n), key=lambda i: len(formatted[i]))
        sorted_texts = [formatted[i] for i in order]
        sorted_vecs = np.asarray(list(model.embed(sorted_texts, batch_size=32)), dtype=np.float32)
        restored = np.empty_like(sorted_vecs)
        for pos, orig_idx in enumerate(order):
            restored[orig_idx] = sorted_vecs[pos]
        return restored

    def _embed_query_and_passages(
        self, query: str, texts: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._cached_query == query and self._cached_query_vec is not None:
            return self._cached_query_vec, self._embed_passages_sorted(texts)
        model = self._get_model()
        batch = [self._format_query(query)] + [self._format_passage(t) for t in texts]
        vectors = np.asarray(list(model.embed(batch, batch_size=32)), dtype=np.float32)
        self._cached_query = query
        self._cached_query_vec = vectors[0]
        return vectors[0], vectors[1:]

    def warmup(self, query: str = "warmup") -> None:
        """Eagerly load Stage-1 embedding model."""
        self._embed_query(query)
        self._embed_passages_sorted(["warmup passage text for onnxruntime arena initialization"])

    def _get_rerank_model(self):
        with self._rerank_lock:
            if self._rerank_model is None and self.rerank_model_name:
                from fastembed import TextEmbedding

                self._rerank_model = TextEmbedding(model_name=self.rerank_model_name, cuda=False)
            return self._rerank_model

    def warmup_reranker(self) -> None:
        """Pre-load the Stage-2 contextual reranker on a background thread during HTTP I/O."""
        if not self.rerank_model_name or self.rerank_model_name == self.model_name:
            return
        model = self._get_rerank_model()
        if model is not None:
            _ = list(model.embed(["warmup"]))

    def score_links(
        self,
        query: str,
        candidates: list[LinkCandidate],
        branch_penalties: dict[str, float] | None = None,
    ) -> list[LinkCandidate]:
        """Score outbound link candidates using cosine + BM25 - depth - branch decay (~2-5ms for 50 links)."""
        if not candidates:
            return []

        penalties = branch_penalties or {}
        representations = [
            f"{c.anchor_text} | {url_path_tokens(c.url)} | {c.context_snippet}"
            for c in candidates
        ]
        q_vec, doc_vecs = self._embed_query_and_passages(query, representations)
        cos_scores = _cosine_similarities(q_vec, doc_vecs)
        bm25_scores = _normalized_bm25(tokenize(query), representations)

        scored: list[LinkCandidate] = []
        for idx, cand in enumerate(candidates):
            branch = url_branch_key(cand.url)
            penalty = float(penalties.get(branch, 0.0))
            final_score = (
                0.65 * float(cos_scores[idx])
                + 0.35 * float(bm25_scores[idx])
                - 0.08 * cand.depth
                - penalty
            )
            scored.append(cand.model_copy(update={"score": round(final_score, 6)}))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored

    def extract_and_score_chunks(
        self,
        query: str,
        url: str,
        text: str,
        depth: int,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
        threshold: float | None = None,
    ) -> list[ScoredChunk]:
        """Split text with Section headers, drop B4 noise, embed Section+text (keeping clean text), and apply adaptive cos-gated floor."""
        pairs = chunk_with_sections(text, chunk_size=chunk_size, overlap=overlap, filter_noise=True)
        if not pairs:
            return []

        # B2: Inject `Section: {heading}` ONLY for embedding; keep ScoredChunk.text clean for quotes.
        embed_texts = [f"Section: {h}\n{p}" if h else p for h, p in pairs]
        clean_pieces = [p for _, p in pairs]

        cutoff = self.chunk_threshold if threshold is None else threshold
        q_vec, doc_vecs = self._embed_query_and_passages(query, embed_texts)
        cos_scores = _cosine_similarities(q_vec, doc_vecs)
        bm25_scores = _normalized_bm25(tokenize(query), embed_texts)
        combined = 0.65 * cos_scores + 0.35 * bm25_scores

        chunks: list[ScoredChunk] = []
        for idx, piece in enumerate(clean_pieces):
            if float(combined[idx]) >= cutoff:
                chunks.append(
                    ScoredChunk(
                        url=url,
                        text=piece,
                        score=round(float(combined[idx]), 6),
                        depth=depth,
                    )
                )

        # B5b: Adaptive fallback when fixed cutoff yields 0 chunks on paraphrased/cross-lingual pages.
        # Strictly gated by semantic cosine >= 0.29 so stopword BM25 hits cannot pass unrelated pages.
        if not chunks and len(combined) > 0:
            max_score = float(combined.max())
            adaptive_floor = max(0.18, 0.72 * max_score)
            for idx, piece in enumerate(clean_pieces):
                if float(cos_scores[idx]) >= 0.29 and float(combined[idx]) >= adaptive_floor:
                    chunks.append(
                        ScoredChunk(
                            url=url,
                            text=piece,
                            score=round(float(combined[idx]), 6),
                            depth=depth,
                        )
                    )

        chunks.sort(key=lambda c: c.score, reverse=True)
        return chunks

    def rerank_chunks(
        self,
        query: str,
        chunks: list[ScoredChunk],
        top_k: int = 12,
        max_candidates: int = 36,
        mmr_lambda: float = 0.72,
    ) -> list[ScoredChunk]:
        """Stage-2 contextual rerank: MiniLM-L12 + gated RRF (k=60) + MMR diversification."""
        if not chunks or not self.rerank_model_name or self.rerank_model_name == self.model_name:
            return sorted(chunks, key=lambda c: c.score, reverse=True)[:top_k]

        pool = sorted(chunks, key=lambda c: c.score, reverse=True)[:max_candidates]
        texts = [c.text for c in pool]
        model = self._get_rerank_model()
        if model is None:
            return pool[:top_k]

        if self._cached_rerank_query == query and self._cached_rerank_query_vec is not None:
            q_vec = self._cached_rerank_query_vec
            doc_vecs = np.asarray(list(model.embed(texts, batch_size=32)), dtype=np.float32)
        else:
            vecs = np.asarray(list(model.embed([query] + texts, batch_size=32)), dtype=np.float32)
            q_vec, doc_vecs = vecs[0], vecs[1:]
            self._cached_rerank_query = query
            self._cached_rerank_query_vec = q_vec

        cos_scores = _cosine_similarities(q_vec, doc_vecs)
        bm25_raw = _raw_bm25(tokenize(query), texts)
        bm25_norm = bm25_raw / float(bm25_raw.max()) if float(bm25_raw.max()) > 1e-12 else np.zeros_like(bm25_raw)
        rrf_scores = _gated_rrf(cos_scores, bm25_raw, k=60.0)
        display_scores = 0.72 * cos_scores + 0.28 * bm25_norm

        selected_indices = _mmr_select(rrf_scores, doc_vecs, top_k=top_k, lambda_mult=mmr_lambda)
        return [
            pool[idx].model_copy(update={"score": round(float(display_scores[idx]), 6)})
            for idx in selected_indices
        ]
