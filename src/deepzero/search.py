"""Multi-provider keyless search with Cyrillic routing, grace-window RRF, mirror dedupe, and hybrid pre-ranking."""

from __future__ import annotations

import asyncio
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import TYPE_CHECKING
from urllib.parse import parse_qsl, unquote, urlparse

import httpx
from curl_cffi.requests import AsyncSession
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from selectolax.lexbor import LexborHTMLParser

from deepzero.cache import SQLiteCache, normalize_url
from deepzero.models import LinkCandidate, SearchMode, SeedResult

if TYPE_CHECKING:
    from deepzero.scorer import LocalScorer

NON_HTML_EXTENSIONS: tuple[str, ...] = (
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico",
    ".zip", ".tar", ".gz", ".rar", ".7z",
    ".mp4", ".mp3", ".wav", ".avi", ".mov", ".mkv",
    ".exe", ".dmg", ".msi",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
)

# Preserve underscores so identifiers like `return_exceptions` stay intact.
_TOKEN_RE = re.compile(r"[^\W]+", re.UNICODE)
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")

_STOPWORDS: frozenset[str] = frozenset(
    {
        # English
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "in", "on", "at", "to", "for", "of", "with", "by", "from", "about",
        "and", "or", "not", "what", "who", "when", "where", "why", "how",
        "which", "does", "did", "do", "can", "could", "should", "would",
        "official", "docs", "documentation", "tutorial", "guide", "explain",
        "tell", "me", "find", "please", "it", "its", "this", "that", "these",
        # Russian
        "и", "в", "во", "на", "с", "со", "к", "по", "о", "об", "от", "до",
        "за", "из", "для", "или", "не", "но", "а", "что", "как", "кто",
        "где", "когда", "почему", "каком", "какой", "какие", "какая",
        "чем", "чему", "чей", "чья", "чье", "его", "ее", "её", "их", "это", "этот",
        "ли", "же", "бы", "есть", "был", "была", "были", "про", "при",
    }
)

_WIKI_META_PATH_RE = re.compile(
    r"/wiki/(?:special|talk|user|user_talk|wikipedia|help|file|template|portal|category|mediawiki|module):",
    re.IGNORECASE,
)

# Domain quality adjustments (measured against real HTTP 403/404 rates & official docs signal).
_HIGH_TRUST_DOMAINS = (
    "docs.python.org",
    "peps.python.org",
    "postgresql.org",
    "docs.rs",
    "doc.rust-lang.org",
    "developer.mozilla.org",
    "github.com",
    "wikipedia.org",
    "postgrespro.com",
    "habr.com",
    "stackoverflow.com",  # Recovered in ~230ms via StackExchange API v2.3 fast-path
    "stackexchange.com",
)
_LOW_TRUST_FARMS = (
    "cheatsheet.today",
    "w3schools.com",
    "tutorialspoint.com",
    "javatpoint.com",
    "programiz.com",
)
_ANTIBOT_FORUMS = (
    "users.rust-lang.org",
    "reddit.com",
)
_OLD_DOC_VER_RE = re.compile(r"/docs/(?:[89]|1[0-7])/")
_MIRROR_SUFFIX_RE = re.compile(r"\s*[-–|]\s*(?:docs\.rs|rust|documentation|python [\d.]+ documentation)\s*$", re.I)
_COMPARISON_RE = re.compile(
    r"^\s*(.+?)\s+(?:vs\.?|versus|против|compared\s+to)\s+(.+?)\s*$",
    re.IGNORECASE,
)

_MODE_BOOST_DOMAINS: dict[str, tuple[str, ...]] = {
    "docs": ("docs.python.org", "peps.python.org", "docs.rs", "doc.rust-lang.org", "developer.mozilla.org", "postgresql.org", "kubernetes.io", "react.dev", "fastapi.tiangolo.com"),
    "code": ("github.com", "gitlab.com", "docs.rs", "stackoverflow.com", "pypi.org", "npmjs.com"),
    "academic": ("arxiv.org", "semanticscholar.org", "aclanthology.org", "openreview.net", "pubmed.ncbi.nlm.nih.gov", "wikipedia.org"),
    "ru": ("ru.wikipedia.org", "habr.com", "postgrespro.ru", "cyberleninka.ru", "tproger.ru"),
}


def expand_comparison_queries(query: str) -> list[str]:
    """Decompose 'A vs B' comparisons into orthogonal sub-queries without any LLM call."""
    m = _COMPARISON_RE.match(query.strip())
    if not m:
        return []
    left = m.group(1).strip(" ?.,")
    right = m.group(2).strip(" ?.,")
    if len(left) < 2 or len(right) < 2:
        return []
    return [_simplify_query(left, max_terms=3) or left, _simplify_query(right, max_terms=3) or right]


def has_cyrillic(text: str) -> bool:
    return bool(_CYRILLIC_RE.search(text))


_PDF_INTENT_RE = re.compile(r"(?:\bpdf\b|filetype\s*:\s*pdf|\bпдф\b)", re.IGNORECASE)


def query_requests_pdf(query: str) -> bool:
    """Return True when the user explicitly asked for PDF documents."""
    return bool(_PDF_INTENT_RE.search(query))


def is_html_url(url: str, allow_pdf: bool = False) -> bool:
    """Return True if URL uses http(s), is not a DDG ad link, and is not a disallowed binary asset."""
    raw = url.strip()
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False
    if "duckduckgo.com" in parsed.netloc.lower() and parsed.path.startswith("/y.js"):
        return False
    path_lower = parsed.path.lower()
    if allow_pdf and path_lower.endswith(".pdf"):
        return True
    return not path_lower.endswith(NON_HTML_EXTENSIONS)


def _is_wiki_meta_url(url: str) -> bool:
    parsed = urlparse(url)
    if _WIKI_META_PATH_RE.search(parsed.path):
        return True
    if "/w/index.php" in parsed.path.lower():
        params = dict(parse_qsl(parsed.query, keep_blank_values=True))
        if params.get("action", "").lower() in {"info", "edit", "history", "raw", "submit", "veaction"}:
            return True
    return False


def _simplify_query(query: str, max_terms: int = 4) -> str:
    """Extract up to max_terms content keywords while preserving underscores in identifiers."""
    tokens = _TOKEN_RE.findall(query.lower())
    keywords = [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]
    if not keywords:
        keywords = [t for t in tokens if len(t) > 1]
    deduped: list[str] = []
    for tok in keywords:
        if tok not in deduped:
            deduped.append(tok)
        if len(deduped) >= max_terms:
            break
    return " ".join(deduped)


def _dedupe_filter(urls: list[str], max_results: int, allow_pdf: bool = False) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in urls:
        url = raw.strip()
        if not url or not is_html_url(url, allow_pdf=allow_pdf) or _is_wiki_meta_url(url):
            continue
        norm = normalize_url(url)
        if norm in seen:
            continue
        seen.add(norm)
        cleaned.append(url)
        if len(cleaned) >= max_results:
            break
    return cleaned


def _domain_adjustment(url: str, mode: SearchMode = "web") -> float:
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    adj = 0.0
    if any(host == d or host.endswith(f".{d}") for d in _HIGH_TRUST_DOMAINS):
        adj += 0.14
    elif any(host == d or host.endswith(f".{d}") for d in _LOW_TRUST_FARMS):
        adj -= 0.10
    elif any(host == d or host.endswith(f".{d}") for d in _ANTIBOT_FORUMS):
        adj -= 0.08
    mode_domains = _MODE_BOOST_DOMAINS.get(mode, ())
    if mode_domains and any(host == d or host.endswith(f".{d}") for d in mode_domains):
        adj += 0.12
    if _OLD_DOC_VER_RE.search(parsed.path):
        adj -= 0.05
    return adj


def _mirror_signature(seed: SeedResult) -> str:
    """Signature for collapsing duplicate documentation mirrors (e.g. rustdoc mirrors)."""
    parsed = urlparse(seed.url)
    path_tail = "/".join([s for s in parsed.path.lower().split("/") if s][-2:])
    if path_tail.endswith(".html") and ("fn." in path_tail or "struct." in path_tail or "/library/" in parsed.path.lower()):
        return f"doc::{path_tail}"
    clean_title = _MIRROR_SUFFIX_RE.sub("", seed.title.strip().lower()).strip()
    if len(clean_title) >= 16:
        return f"title::{clean_title}"
    return f"url::{normalize_url(seed.url)}"


def _unwrap_ddg_url(href: str) -> str:
    """Decode DuckDuckGo redirect links (//duckduckgo.com/l/?uddg=...) to direct URLs."""
    raw = href.strip()
    if raw.startswith("//"):
        raw = f"https:{raw}"
    parsed = urlparse(raw)
    if "duckduckgo.com" in parsed.netloc.lower() and parsed.path.startswith("/l/"):
        params = dict(parse_qsl(parsed.query))
        target = params.get("uddg")
        if target:
            return unquote(target)
    return raw


def _ddgs_search_sync(query: str, max_results: int) -> list[str]:
    return [r.url for r in _ddgs_search_items_sync(query, max_results)]


def _ddgs_search_items_sync(query: str, max_results: int) -> list[SeedResult]:
    """Run ddgs with explicit region (avoids wt.wikipedia.org DNS crash in ddgs 9.16.1)."""
    region = "ru-ru" if has_cyrillic(query) else "us-en"
    fetch_count = max(max_results * 2, 10)
    simplified = _simplify_query(query, max_terms=4)
    attempts: list[str] = [query]
    if simplified and simplified != query.lower().strip():
        attempts.append(simplified)

    collected: list[SeedResult] = []
    with DDGS() as ddgs:
        for attempt_query in attempts:
            try:
                rows = ddgs.text(attempt_query, region=region, max_results=fetch_count)
            except DDGSException:
                rows = []
            for row in rows or []:
                href = row.get("href") or row.get("url")
                if not isinstance(href, str) or not is_html_url(href) or _is_wiki_meta_url(href):
                    continue
                collected.append(
                    SeedResult(
                        url=href.strip(),
                        title=str(row.get("title") or "").strip(),
                        snippet=str(row.get("body") or "").strip(),
                        providers=["ddgs"],
                    )
                )
            if len(collected) >= min(max_results, 3):
                break
    return collected


async def _ddg_html_fallback(query: str, max_results: int) -> list[str]:
    return [r.url for r in await _ddg_html_items(query, max_results)]


async def _ddg_html_items(query: str, max_results: int) -> list[SeedResult]:
    """Direct curl_cffi DDG HTML search extracting URL, title, and snippet (EN only)."""
    if has_cyrillic(query):
        return []
    try:
        async with AsyncSession(impersonate="chrome") as session:
            resp = await session.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                timeout=(3.0, 6.0),
            )
            if resp.status_code != 200 or not resp.text:
                return []
    except Exception:
        return []

    tree = LexborHTMLParser(resp.text)
    results: list[SeedResult] = []
    for block in tree.css("div.result"):
        a = block.css_first("a.result__a")
        if a is None:
            continue
        href = _unwrap_ddg_url(a.attributes.get("href") or "")
        if not href or not is_html_url(href) or _is_wiki_meta_url(href):
            continue
        snip_node = block.css_first("a.result__snippet") or block.css_first(".result__snippet")
        results.append(
            SeedResult(
                url=href,
                title=a.text(deep=True).strip(),
                snippet=snip_node.text(deep=True).strip() if snip_node else "",
                providers=["ddg_html"],
            )
        )
        if len(results) >= max_results * 2:
            break
    return results


async def _ddg_lite_items(query: str, max_results: int) -> list[SeedResult]:
    """DDG Lite GET endpoint — works reliably for both EN and Cyrillic queries."""
    params = {"q": query}
    if has_cyrillic(query):
        params["kl"] = "ru-ru"
    try:
        async with AsyncSession(impersonate="chrome") as session:
            resp = await session.get(
                "https://lite.duckduckgo.com/lite/",
                params=params,
                timeout=(3.0, 6.0),
            )
            if resp.status_code != 200 or not resp.text:
                return []
    except Exception:
        return []

    tree = LexborHTMLParser(resp.text)
    results: list[SeedResult] = []
    for a in tree.css("a.result-link"):
        href = _unwrap_ddg_url(a.attributes.get("href") or "")
        if not href or not is_html_url(href) or _is_wiki_meta_url(href):
            continue
        snippet = ""
        parent_tr = a.parent.parent if a.parent is not None else None
        if parent_tr is not None and parent_tr.next is not None:
            snip_td = parent_tr.next.css_first("td.result-snippet")
            if snip_td is not None:
                snippet = snip_td.text(deep=True).strip()
        results.append(
            SeedResult(
                url=href,
                title=a.text(deep=True).strip(),
                snippet=snippet,
                providers=["ddg_lite"],
            )
        )
        if len(results) >= max_results * 2:
            break
    return results


async def _wiki_search_items(query: str, max_results: int = 5) -> list[SeedResult]:
    """Wikipedia Action API search (action=query&list=search) — works 5/5 on EN & RU."""
    lang = "ru" if has_cyrillic(query) else "en"
    search_term = _simplify_query(query, max_terms=4) or query
    try:
        async with AsyncSession(impersonate="chrome") as session:
            resp = await session.get(
                f"https://{lang}.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": search_term,
                    "srlimit": min(max_results, 5),
                    "format": "json",
                },
                headers={"User-Agent": "DeepZero/0.3 (+https://github.com/deepzero)"},
                timeout=(2.5, 4.0),
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
    except Exception:
        return []

    results: list[SeedResult] = []
    for row in data.get("query", {}).get("search", []) or []:
        title = str(row.get("title") or "").strip()
        if not title:
            continue
        slug = title.replace(" ", "_")
        raw_snip = str(row.get("snippet") or "")
        clean_snip = re.sub(r"<[^>]+>", "", raw_snip).strip()
        url = f"https://{lang}.wikipedia.org/wiki/{slug}"
        if _is_wiki_meta_url(url):
            continue
        results.append(
            SeedResult(url=url, title=title, snippet=clean_snip, providers=["wiki"])
        )
    return results


async def _arxiv_search_items(query: str, max_results: int = 5) -> list[SeedResult]:
    """Free official arXiv Atom API search (used in academic Focus Mode)."""
    term = _simplify_query(query, max_terms=5) or query
    try:
        async with AsyncSession(impersonate="chrome") as session:
            resp = await session.get(
                "https://export.arxiv.org/api/query",
                params={"search_query": f"all:{term}", "max_results": min(max_results, 6)},
                timeout=(3.0, 5.0),
            )
            if resp.status_code != 200 or not resp.text:
                return []
    except Exception:
        return []

    results: list[SeedResult] = []
    ns = {"a": "http://www.w3.org/2005/Atom"}
    try:
        root = ET.fromstring(resp.text)
    except ET.ParseError:
        return []
    for entry in root.findall("a:entry", ns):
        id_node = entry.find("a:id", ns)
        title_node = entry.find("a:title", ns)
        sum_node = entry.find("a:summary", ns)
        if id_node is None or not id_node.text:
            continue
        url = id_node.text.strip().replace("http://", "https://")
        results.append(
            SeedResult(
                url=url,
                title=re.sub(r"\s+", " ", (title_node.text or "")).strip() if title_node is not None else "",
                snippet=re.sub(r"\s+", " ", (sum_node.text or ""))[:220].strip() if sum_node is not None else "",
                providers=["arxiv"],
            )
        )
    return results


async def _github_repo_search_items(query: str, max_results: int = 5) -> list[SeedResult]:
    """Free unauthenticated GitHub repository search API (used in code Focus Mode)."""
    term = _simplify_query(query, max_terms=4) or query
    try:
        async with AsyncSession(impersonate="chrome") as session:
            resp = await session.get(
                "https://api.github.com/search/repositories",
                params={"q": term, "per_page": min(max_results, 5), "sort": "stars"},
                headers={"Accept": "application/vnd.github+json", "User-Agent": "DeepZero/0.4"},
                timeout=(3.0, 5.0),
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
    except Exception:
        return []

    results: list[SeedResult] = []
    for repo in data.get("items", []) or []:
        url = str(repo.get("html_url") or "").strip()
        if not url:
            continue
        results.append(
            SeedResult(
                url=url,
                title=str(repo.get("full_name") or "").strip(),
                snippet=str(repo.get("description") or "").strip()[:200],
                providers=["github"],
            )
        )
    return results


async def _openalex_search_items(query: str, max_results: int = 5) -> list[SeedResult]:
    """Free keyless OpenAlex API returning scholarly works and direct open-access PDF links."""
    term = _simplify_query(query, max_terms=6) or query
    try:
        async with httpx.AsyncClient(timeout=5.0, follow_redirects=True) as client:
            resp = await client.get(
                "https://api.openalex.org/works",
                params={"search": term, "per-page": min(max_results, 6), "mailto": "deepzero@example.org"},
                headers={"User-Agent": "DeepZero/0.7 (https://github.com/roman10899/deepzero)"},
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
    except Exception:
        return []

    results: list[SeedResult] = []
    for work in data.get("results", []) or []:
        oa = work.get("open_access") or {}
        oa_url = str(oa.get("oa_url") or "").strip()
        primary = work.get("primary_location") or {}
        landing = str(primary.get("landing_page_url") or "").strip()
        url = oa_url or landing or str(work.get("doi") or "").strip()
        if not url.startswith("http"):
            continue
        title = str(work.get("title") or "").strip()
        year = work.get("publication_year")
        snippet = f"OpenAlex scholarly work ({year})" if year else "OpenAlex scholarly work"
        results.append(SeedResult(url=url, title=title, snippet=snippet, providers=["openalex"]))
    return results


async def _openlibrary_search_items(query: str, max_results: int = 4) -> list[SeedResult]:
    """Free keyless OpenLibrary Search API for books, editions, ISBNs, and availability."""
    term = _simplify_query(query, max_terms=6) or query
    try:
        async with httpx.AsyncClient(timeout=4.5, follow_redirects=True) as client:
            resp = await client.get(
                "https://openlibrary.org/search.json",
                params={"q": term, "limit": min(max_results, 5), "fields": "key,title,author_name,first_publish_year,isbn,ebook_access"},
                headers={"User-Agent": "DeepZero/0.7 (https://github.com/roman10899/deepzero)"},
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
    except Exception:
        return []

    results: list[SeedResult] = []
    for doc in data.get("docs", []) or []:
        key = str(doc.get("key") or "").strip()
        if not key:
            continue
        url = f"https://openlibrary.org{key}"
        title = str(doc.get("title") or "").strip()
        authors = ", ".join((doc.get("author_name") or [])[:2])
        isbn_list = doc.get("isbn") or []
        isbn = f" ISBN:{isbn_list[0]}" if isbn_list else ""
        access = str(doc.get("ebook_access") or "").strip()
        snippet = f"{title} by {authors} ({doc.get('first_publish_year', '')}) access={access}{isbn}".strip()
        results.append(SeedResult(url=url, title=title, snippet=snippet[:220], providers=["openlibrary"]))
    return results


async def _marginalia_search_items(query: str, max_results: int = 5) -> list[SeedResult]:
    """Independent Marginalia search index (public rate-limited key) for indie blogs and docs."""
    term = _simplify_query(query, max_terms=4) or query
    try:
        async with httpx.AsyncClient(timeout=4.5, follow_redirects=True) as client:
            resp = await client.get(
                "https://api2.marginalia-search.com/search",
                params={"query": term, "count": min(max_results, 8)},
                headers={"API-Key": "public", "User-Agent": "DeepZero/0.7"},
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
    except Exception:
        return []

    results: list[SeedResult] = []
    for item in data.get("results", []) or []:
        url = str(item.get("url") or "").strip()
        if not url.startswith("http"):
            continue
        results.append(
            SeedResult(
                url=url,
                title=str(item.get("title") or "").strip(),
                snippet=str(item.get("description") or "").strip()[:220],
                providers=["marginalia"],
            )
        )
    return results


def rm3_expand_query(query: str, seeds: list[SeedResult], max_extra: int = 2) -> str | None:
    """Zero-LLM pseudo-relevance feedback (RM3-style) extracting high-signal terms from pass-1 snippets."""
    if not seeds or max_extra <= 0:
        return None
    from collections import Counter

    orig_tokens = {t for t in _TOKEN_RE.findall(query.lower()) if len(t) > 2}
    tf: Counter[str] = Counter()
    for s in seeds[:6]:
        text = f"{s.title} {s.snippet}".lower()
        for tok in _TOKEN_RE.findall(text):
            if len(tok) <= 3 or tok in _STOPWORDS or tok in orig_tokens or tok.isdigit():
                continue
            tf[tok] += 1
    extras = [tok for tok, cnt in tf.most_common(max_extra) if cnt >= 2]
    if not extras:
        return None
    base = _simplify_query(query, max_terms=4) or query.strip()
    return f"{base} {' '.join(extras)}"


_BOOK_INTENT_RE = re.compile(r"\b(?:book|ebook|essay|essays|isbn|author|книга|книгу|учебник|эссе|автор)\b", re.I)


async def _brave_html_fallback(query: str, max_results: int) -> list[str]:
    """Last-resort keyless curl_cffi fallback against Brave Search HTML."""
    try:
        async with AsyncSession(impersonate="chrome") as session:
            resp = await session.get(
                "https://search.brave.com/search",
                params={"q": query},
                timeout=(3.0, 6.0),
            )
            if resp.status_code != 200 or not resp.text:
                return []
    except Exception:
        return []

    tree = LexborHTMLParser(resp.text)
    nodes = tree.css('div[data-type="web"] a[href^="http"]') or tree.css('div.snippet a[href^="http"]')
    urls: list[str] = []
    for node in nodes:
        href = (node.attributes.get("href") or "").strip()
        if not href:
            continue
        host = urlparse(href).netloc.lower()
        if "brave.com" in host or host in {"twitter.com", "x.com", "facebook.com"}:
            continue
        urls.append(href)
        if len(urls) >= max_results * 2:
            break
    return urls


async def _searxng_search(query: str, max_results: int, searxng_url: str) -> list[str]:
    endpoint = f"{searxng_url.rstrip('/')}/search"
    async with httpx.AsyncClient(timeout=12.0) as client:
        resp = await client.get(
            endpoint,
            params={"q": query, "format": "json"},
            headers={"Accept": "application/json"},
        )
        resp.raise_for_status()
        payload = resp.json()
    raw_results = payload.get("results", [])
    return [
        item["url"]
        for item in raw_results
        if isinstance(item, dict) and isinstance(item.get("url"), str)
    ]


def _fuse_and_rank_seeds(
    query: str,
    provider_batches: list[tuple[str, float, list[SeedResult]]],
    max_results: int,
    scorer: LocalScorer | None = None,
    max_per_domain: int = 2,
    mode: SearchMode = "web",
) -> list[SeedResult]:
    """Combine multi-provider results via RRF + optional LocalScorer + domain heuristics + mirror dedupe."""
    by_norm: dict[str, SeedResult] = {}
    rrf_scores: dict[str, float] = defaultdict(float)
    rrf_k = 30.0

    for prov_name, weight, items in provider_batches:
        seen_in_prov: set[str] = set()
        for rank, item in enumerate(items, start=1):
            if not is_html_url(item.url) or _is_wiki_meta_url(item.url):
                continue
            norm = normalize_url(item.url)
            if norm in seen_in_prov:
                continue
            seen_in_prov.add(norm)
            rrf_scores[norm] += weight / (rrf_k + rank)

            existing = by_norm.get(norm)
            if existing is None:
                by_norm[norm] = SeedResult(
                    url=item.url,
                    title=item.title,
                    snippet=item.snippet,
                    providers=[prov_name],
                )
            else:
                if prov_name not in existing.providers:
                    existing.providers.append(prov_name)
                if len(item.title) > len(existing.title):
                    existing.title = item.title
                if len(item.snippet) > len(existing.snippet):
                    existing.snippet = item.snippet

    if not by_norm:
        return []

    norms = list(by_norm.keys())
    max_rrf = max(rrf_scores.values()) or 1.0

    sem_by_norm: dict[str, float] = {}
    if scorer is not None:
        cands = [
            LinkCandidate(
                url=by_norm[n].url,
                anchor_text=by_norm[n].title,
                context_snippet=by_norm[n].snippet,
                depth=0,
            )
            for n in norms
        ]
        try:
            scored_cands = scorer.score_links(query, cands)
            for sc in scored_cands:
                sem_by_norm[normalize_url(sc.url)] = max(0.0, min(1.0, sc.score))
        except Exception:
            pass

    ranked: list[SeedResult] = []
    for norm in norms:
        seed = by_norm[norm]
        rrf_norm = rrf_scores[norm] / max_rrf
        sem = sem_by_norm.get(norm, rrf_norm)
        adj = _domain_adjustment(seed.url, mode=mode)
        final = 0.45 * rrf_norm + 0.40 * sem + adj if sem_by_norm else rrf_norm + adj
        ranked.append(seed.model_copy(update={"score": round(final, 6)}))

    ranked.sort(key=lambda s: s.score, reverse=True)

    # Mirror dedupe + per-domain diversity cap (overflow fills remaining slots if needed).
    selected: list[SeedResult] = []
    overflow: list[SeedResult] = []
    seen_mirrors: set[str] = set()
    domain_counts: dict[str, int] = defaultdict(int)

    for seed in ranked:
        sig = _mirror_signature(seed)
        if sig in seen_mirrors:
            continue
        seen_mirrors.add(sig)
        dom = urlparse(seed.url).netloc.lower()
        if domain_counts[dom] < max_per_domain:
            domain_counts[dom] += 1
            selected.append(seed)
            if len(selected) >= max_results:
                return selected
        else:
            overflow.append(seed)

    for seed in overflow:
        selected.append(seed)
        if len(selected) >= max_results:
            break
    return selected


async def search_seeds(
    query: str,
    max_results: int = 12,
    searxng_url: str | None = None,
    cache: SQLiteCache | None = None,
    scorer: LocalScorer | None = None,
    mode: SearchMode = "web",
    bypass_cache: bool = False,
) -> list[SeedResult]:
    """Multi-provider search with Focus Modes, PDF intent, A-vs-B fan-out, and hybrid RRF pre-ranking."""
    if max_results <= 0 or not query.strip():
        return []

    wants_pdf = query_requests_pdf(query)
    cache_key = f"[{mode}] {query}" if mode != "web" else query
    if cache is not None and not searxng_url and not bypass_cache:
        cached = await cache.get_search(cache_key)
        # Do not get trapped inside a stale tiny (<4 URL) cached result list.
        if cached and len(cached) >= min(4, max_results):
            return [
                SeedResult(url=u, score=round(1.0 - i * 0.02, 4), providers=["cache"])
                for i, u in enumerate(_dedupe_filter(cached, max_results, allow_pdf=wants_pdf))
            ]

    if searxng_url:
        raw_urls = await _searxng_search(query, max_results, searxng_url)
        return [
            SeedResult(url=u, score=round(1.0 - i * 0.02, 4), providers=["searxng"])
            for i, u in enumerate(_dedupe_filter(raw_urls, max_results, allow_pdf=wants_pdf))
        ]

    is_ru = mode == "ru" or has_cyrillic(query)
    simp = _simplify_query(query, max_terms=4) or query

    tasks: list[tuple[str, float, asyncio.Task[list[SeedResult]]]] = []
    if is_ru:
        tasks.append(("ddg_lite", 1.0, asyncio.create_task(_ddg_lite_items(query, max_results))))
        tasks.append(("ddgs", 0.85, asyncio.create_task(asyncio.to_thread(_ddgs_search_items_sync, query, max_results))))
        tasks.append(("wiki", 0.65, asyncio.create_task(_wiki_search_items(simp, max_results=5))))
    else:
        tasks.append(("ddg_html", 1.0, asyncio.create_task(_ddg_html_items(query, max_results))))
        if simp != query.lower().strip():
            tasks.append(("ddg_lite_simp", 0.75, asyncio.create_task(_ddg_lite_items(simp, max_results))))
        tasks.append(("ddgs", 0.80, asyncio.create_task(asyncio.to_thread(_ddgs_search_items_sync, query, max_results))))
        tasks.append(("wiki", 0.45, asyncio.create_task(_wiki_search_items(simp, max_results=5))))

    # When user explicitly requests PDFs, add a targeted filetype:pdf search in parallel.
    if wants_pdf and "filetype:" not in query.lower():
        pdf_query = f"{simp} filetype:pdf"
        tasks.append(("ddg_lite_pdf", 1.10, asyncio.create_task(_ddg_lite_items(pdf_query, max_results))))
        tasks.append(("ddgs_pdf", 1.00, asyncio.create_task(asyncio.to_thread(_ddgs_search_items_sync, pdf_query, max_results))))

    # Focus mode specialized free API providers.
    if mode == "academic":
        tasks.append(("arxiv", 1.15, asyncio.create_task(_arxiv_search_items(query, max_results=6))))
        tasks.append(("openalex", 1.10, asyncio.create_task(_openalex_search_items(query, max_results=6))))
    elif mode == "code":
        tasks.append(("github", 1.05, asyncio.create_task(_github_repo_search_items(query, max_results=6))))

    # Expand search scope cleanly on deep runs, book intents, or broad web queries.
    if bypass_cache or _BOOK_INTENT_RE.search(query):
        tasks.append(("openlibrary", 0.70, asyncio.create_task(_openlibrary_search_items(query, max_results=4))))
    if bypass_cache or mode in {"web", "docs", "code"}:
        tasks.append(("marginalia", 0.60, asyncio.create_task(_marginalia_search_items(query, max_results=5))))
    if bypass_cache and mode != "academic":
        tasks.append(("openalex", 0.55, asyncio.create_task(_openalex_search_items(query, max_results=4))))

    # Orthogonal non-LLM fan-out for "A vs B" comparisons.
    for idx, sub_q in enumerate(expand_comparison_queries(query)):
        if is_ru or has_cyrillic(sub_q):
            tasks.append((f"cmp_lite_{idx}", 0.55, asyncio.create_task(_ddg_lite_items(sub_q, max_results=6))))
        else:
            tasks.append((f"cmp_html_{idx}", 0.55, asyncio.create_task(_ddg_html_items(sub_q, max_results=6))))

    task_meta = {t: (name, w) for name, w, t in tasks}
    pending: set[asyncio.Task[list[SeedResult]]] = set(task_meta.keys())
    batches: list[tuple[str, float, list[SeedResult]]] = []
    grace_deadline: float | None = None
    loop = asyncio.get_running_loop()
    hard_deadline = loop.time() + (6.5 if bypass_cache else 4.2)

    while pending:
        now = loop.time()
        limit = min(grace_deadline, hard_deadline) if grace_deadline is not None else hard_deadline
        timeout = max(0.05, limit - now)
        done, pending = await asyncio.wait(pending, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        if not done:
            break
        for t in done:
            name, weight = task_meta[t]
            try:
                res = t.result()
            except Exception:
                res = []
            if res:
                batches.append((name, weight, res))
                if grace_deadline is None and len(res) >= 3:
                    grace_deadline = min(loop.time() + (2.0 if bypass_cache else 1.5), hard_deadline)

    for leftover in pending:
        leftover.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)

    # Filter out disallowed binary URLs (while preserving .pdf when user requested PDFs).
    filtered_batches: list[tuple[str, float, list[SeedResult]]] = []
    for name, weight, items in batches:
        kept = [it for it in items if is_html_url(it.url, allow_pdf=wants_pdf) and not _is_wiki_meta_url(it.url)]
        if kept:
            filtered_batches.append((name, weight, kept))

    max_per_dom = 3 if bypass_cache else 2
    fused = _fuse_and_rank_seeds(
        query,
        filtered_batches,
        max_results=max_results,
        max_per_domain=max_per_dom,
        scorer=scorer,
        mode=mode,
    )

    # Zero-LLM RM3 pseudo-relevance feedback pass in deep mode to eliminate vocabulary mismatch.
    if bypass_cache and fused:
        expanded = rm3_expand_query(query, fused, max_extra=2)
        if expanded:
            rm3_items = await _ddg_lite_items(expanded, max_results=6)
            rm3_kept = [it for it in rm3_items if is_html_url(it.url, allow_pdf=wants_pdf) and not _is_wiki_meta_url(it.url)]
            if rm3_kept:
                filtered_batches.append(("rm3_prf", 0.65, rm3_kept))
                fused = _fuse_and_rank_seeds(
                    query,
                    filtered_batches,
                    max_results=max_results,
                    max_per_domain=max_per_dom,
                    scorer=scorer,
                    mode=mode,
                )

    # Widen recall via Brave HTML fallback whenever providers returned fewer than 6 results.
    if len(fused) < min(6, max_results):
        brave_urls = await _brave_html_fallback(query, max_results)
        seen_norms = {normalize_url(s.url) for s in fused}
        for i, u in enumerate(_dedupe_filter(brave_urls, max_results, allow_pdf=wants_pdf)):
            norm = normalize_url(u)
            if norm not in seen_norms:
                seen_norms.add(norm)
                fused.append(SeedResult(url=u, score=round(0.5 - i * 0.02, 4), providers=["brave"]))
                if len(fused) >= max_results:
                    break

    if cache is not None and fused:
        await cache.set_search(cache_key, [s.url for s in fused])
    return fused


async def search_seed_urls(
    query: str,
    max_results: int = 12,
    searxng_url: str | None = None,
    cache: SQLiteCache | None = None,
    scorer: LocalScorer | None = None,
) -> list[str]:
    """Backward-compatible wrapper returning ordered seed URLs."""
    if max_results <= 0 or not query.strip():
        return []
    if cache is not None and not searxng_url:
        cached = await cache.get_search(query)
        if cached:
            return _dedupe_filter(cached, max_results)
    if searxng_url:
        raw_urls = await _searxng_search(query, max_results, searxng_url)
        return _dedupe_filter(raw_urls, max_results)

    # Lightweight fast path preserving internal helper patchability for unit tests.
    raw_ddgs = await asyncio.to_thread(_ddgs_search_sync, query, max_results)
    filtered = _dedupe_filter(raw_ddgs, max_results)
    if len(filtered) < min(max_results, 3):
        raw_html = await _ddg_html_fallback(query, max_results)
        filtered = _dedupe_filter(filtered + raw_html, max_results)
    if not filtered:
        seeds = await search_seeds(query, max_results=max_results, cache=None, scorer=scorer)
        filtered = [s.url for s in seeds]
    if cache is not None and filtered:
        await cache.set_search(query, filtered)
    return filtered
