"""Semantic best-first frontier with URL normalization, trap guards, and branch decay."""

from __future__ import annotations

import heapq
import re
from collections import defaultdict
from urllib.parse import parse_qsl, urlparse

from deepzero.cache import normalize_url
from deepzero.models import LinkCandidate
from deepzero.scorer import url_branch_key
from deepzero.search import is_html_url

_DATE_PATH_RE = re.compile(
    # Block bare calendar/archive loops, NOT dated articles like /2025/05/12/my-article-slug!
    r"(?:/\d{4}/\d{2}/\d{2}/?$)"
    r"|(?:/\d{4}-\d{2}-\d{2}/?$)"
    r"|(?:/calendar(?:/|$))"
    r"|(?:/archive/\d{4}/\d{2}/?$)",
    re.IGNORECASE,
)
_DATE_QUERY_KEYS = {"date", "day", "month", "year", "cal", "calendar"}
_WIKI_META_RE = re.compile(
    r"/wiki/(?:special|talk|user|user_talk|wikipedia|help|file|template|portal|category|mediawiki|module):",
    re.IGNORECASE,
)
_NOISE_PATH_RE = re.compile(
    r"/(?:login|signin|sign-in|signup|sign-up|register|logout|privacy-policy|terms-of-service|cookie-policy)(?:/|$)",
    re.IGNORECASE,
)
_SHARE_TRAP_RE = re.compile(
    r"(?:^https?://(?:www\.)?(?:twitter\.com/intent|x\.com/intent|linkedin\.com/sharearticle|facebook\.com/sharer|pinterest\.com/pin/create|reddit\.com/submit|t\.me/share|api\.whatsapp\.com/send|wa\.me/)|typeform\.com/to/)",
    re.IGNORECASE,
)
_WIKI_NOISE_ACTIONS = {"info", "edit", "history", "raw", "submit", "veaction"}


def _has_repeating_segments(path: str) -> bool:
    """Reject repeating path segment loops such as /a/a or /a/b/a/b."""
    segments = [seg for seg in path.lower().split("/") if seg]
    if len(segments) < 2:
        return False
    # Adjacent identical segment (/foo/foo)
    for i in range(len(segments) - 1):
        if segments[i] == segments[i + 1]:
            return True
    # Repeating 2-segment cycle (/a/b/a/b) or higher repeats
    seen_pairs: set[tuple[str, str]] = set()
    for i in range(len(segments) - 1):
        pair = (segments[i], segments[i + 1])
        if pair in seen_pairs:
            return True
        seen_pairs.add(pair)
    # Single segment repeated 3+ times anywhere
    counts: dict[str, int] = defaultdict(int)
    for seg in segments:
        counts[seg] += 1
        if counts[seg] >= 3:
            return True
    return False


def is_trap_url(url: str) -> bool:
    """Return True if URL looks like a crawler trap (date loop, share intent, query bloat, wiki meta, repeating path)."""
    if _SHARE_TRAP_RE.search(url):
        return True
    parsed = urlparse(url)
    if _DATE_PATH_RE.search(parsed.path):
        return True
    if _WIKI_META_RE.search(parsed.path):
        return True
    if _NOISE_PATH_RE.search(parsed.path):
        return True
    params = parse_qsl(parsed.query, keep_blank_values=True)
    if len(params) > 6:
        return True
    for k, v in params:
        kl = k.lower()
        if kl in {"cal", "calendar"}:
            return True
        if "/w/index.php" in parsed.path.lower() and kl == "action" and v.lower() in _WIKI_NOISE_ACTIONS:
            return True
    if _has_repeating_segments(parsed.path):
        return True
    return False


class SemanticFrontier:
    """Best-first max-heap queue enforcing depth, per-domain limits, traps, and branch decay."""

    def __init__(
        self,
        max_depth: int = 3,
        max_pages_per_domain: int = 8,
        decay_miss_limit: int = 2,
        decay_penalty_step: float = 0.25,
        allow_pdf: bool = False,
        explore_ratio: float = 0.0,
    ) -> None:
        self.max_depth = max_depth
        self.max_pages_per_domain = max_pages_per_domain
        self.decay_miss_limit = decay_miss_limit
        self.decay_penalty_step = decay_penalty_step
        self.allow_pdf = allow_pdf
        self.explore_ratio = max(0.0, min(0.5, explore_ratio))

        self._heap: list[tuple[float, int, float, LinkCandidate]] = []
        self._counter = 0
        self._pop_count = 0
        self.seen_urls: set[str] = set()
        self.domain_counts: dict[str, int] = defaultdict(int)
        self.branch_penalties: dict[str, float] = {}
        self._consecutive_misses: dict[str, int] = defaultdict(int)

        self.links_discovered: int = 0
        self.links_pruned: int = 0
        self.dropped_urls: list[tuple[str, str]] = []

    def _record_drop(self, url: str, reason: str) -> None:
        if len(self.dropped_urls) < 80:
            self.dropped_urls.append((url, reason))

    def __len__(self) -> int:
        return len(self._heap)

    def _domain(self, url: str) -> str:
        return urlparse(url).netloc.lower()

    def push(self, candidate: LinkCandidate, is_seed: bool = False) -> bool:
        """Validate, deduplicate, and push a scored link candidate onto the frontier."""
        norm = normalize_url(candidate.url)
        if norm in self.seen_urls:
            return False

        self.links_discovered += 1

        if not is_html_url(norm, allow_pdf=self.allow_pdf):
            self.links_pruned += 1
            self._record_drop(norm, "non_html")
            return False

        if candidate.depth > self.max_depth:
            self.links_pruned += 1
            self._record_drop(norm, "max_depth")
            return False

        if not is_seed and is_trap_url(norm):
            self.links_pruned += 1
            self._record_drop(norm, "trap")
            return False

        domain = self._domain(norm)
        if self.domain_counts[domain] >= self.max_pages_per_domain:
            self.links_pruned += 1
            self._record_drop(norm, "domain_cap")
            return False

        self.seen_urls.add(norm)
        branch = url_branch_key(norm)
        penalty = self.branch_penalties.get(branch, 0.0)
        entry = candidate.model_copy(update={"url": norm})
        self._counter += 1
        # Stored score already reflects any penalty known at push time.
        heapq.heappush(self._heap, (-entry.score, self._counter, penalty, entry))
        return True

    def push_many(self, candidates: list[LinkCandidate], is_seed: bool = False) -> int:
        """Push a batch of candidates and return the number accepted."""
        return sum(1 for cand in candidates if self.push(cand, is_seed=is_seed))

    def pop(self) -> LinkCandidate | None:
        """Pop highest-scoring candidate, with optional UCB1-style under-explored domain slots."""
        if not self._heap:
            return None

        self._pop_count += 1
        interval = max(2, int(round(1.0 / self.explore_ratio))) if self.explore_ratio > 0.0 else 0
        do_explore = (
            interval > 0
            and self._pop_count >= 3
            and len(self._heap) > 1
            and ((self._pop_count - 3) % interval == 0)
        )
        if do_explore:
            import math

            total_n = max(1, sum(self.domain_counts.values()))
            best_idx = -1
            best_ucb = -1e9
            for idx, (neg_score, _seq, pushed_penalty, cand) in enumerate(self._heap):
                dom = self._domain(cand.url)
                n_dom = self.domain_counts[dom]
                if n_dom >= self.max_pages_per_domain:
                    continue
                branch = url_branch_key(cand.url)
                cur_pen = self.branch_penalties.get(branch, 0.0)
                base_score = (-neg_score) - max(0.0, cur_pen - pushed_penalty)
                ucb = base_score + 0.25 * math.sqrt(math.log(total_n + 1.0) / (n_dom + 1.0))
                if ucb > best_ucb:
                    best_ucb = ucb
                    best_idx = idx
            if best_idx >= 0:
                _, _, _, cand = self._heap.pop(best_idx)
                heapq.heapify(self._heap)
                self.domain_counts[self._domain(cand.url)] += 1
                return cand

        while self._heap:
            neg_score, seq, pushed_penalty, cand = heapq.heappop(self._heap)
            domain = self._domain(cand.url)
            if self.domain_counts[domain] >= self.max_pages_per_domain:
                self.links_pruned += 1
                self._record_drop(cand.url, "domain_cap")
                continue

            branch = url_branch_key(cand.url)
            current_penalty = self.branch_penalties.get(branch, 0.0)
            if current_penalty > pushed_penalty + 1e-9:
                delta = current_penalty - pushed_penalty
                updated = cand.model_copy(update={"score": round(cand.score - delta, 6)})
                heapq.heappush(self._heap, (-updated.score, seq, current_penalty, updated))
                continue

            self.domain_counts[domain] += 1
            return cand
        return None

    def record_page_outcome(self, url: str, relevant_chunks: int) -> float:
        """Update branch decay stats after evaluating a page; return current branch penalty."""
        branch = url_branch_key(normalize_url(url))
        if relevant_chunks > 0:
            self._consecutive_misses[branch] = 0
            return self.branch_penalties.get(branch, 0.0)

        self._consecutive_misses[branch] += 1
        if self._consecutive_misses[branch] >= self.decay_miss_limit:
            self._consecutive_misses[branch] = 0
            self.branch_penalties[branch] = round(
                self.branch_penalties.get(branch, 0.0) + self.decay_penalty_step, 6
            )
        return self.branch_penalties.get(branch, 0.0)

    def can_visit_url(self, url: str, depth: int) -> bool:
        """Lightweight pre-check before spending CPU scoring a link."""
        norm = normalize_url(url)
        if norm in self.seen_urls:
            return False
        if depth > self.max_depth:
            self.links_discovered += 1
            self.links_pruned += 1
            self._record_drop(norm, "max_depth")
            self.seen_urls.add(norm)
            return False
        if not is_html_url(norm, allow_pdf=self.allow_pdf):
            self.links_discovered += 1
            self.links_pruned += 1
            self._record_drop(norm, "non_html")
            self.seen_urls.add(norm)
            return False
        if is_trap_url(norm):
            self.links_discovered += 1
            self.links_pruned += 1
            self._record_drop(norm, "trap")
            self.seen_urls.add(norm)
            return False
        if self.domain_counts[self._domain(norm)] >= self.max_pages_per_domain:
            self.links_discovered += 1
            self.links_pruned += 1
            self._record_drop(norm, "domain_cap")
            self.seen_urls.add(norm)
            return False
        return True
