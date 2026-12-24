"""Hybrid async fetcher with SSRF guards, public API fast-paths, __NEXT_DATA__ SSR extraction, politeness, and optimized Playwright fallback."""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
import urllib.robotparser
from typing import Any
from urllib.parse import unquote, urljoin, urlparse

import trafilatura
from curl_cffi.requests import AsyncSession
from selectolax.lexbor import LexborHTMLParser as HTMLParser

from deepzero.cache import SQLiteCache, normalize_url
from deepzero.models import LinkCandidate, PageResult
from deepzero.search import is_html_url
from deepzero.security import (
    is_antibot_page,
    is_loopback_host,
    sanitize_html_for_extraction,
    strip_invisible_unicode,
    url_origin,
    validate_crawl_url,
)

MAX_HTML_BYTES = 2_000_000
MAX_REDIRECTS = 5
USER_AGENT = "DeepZero/0.3 (+https://github.com/deepzero; polite-local-navigator)"

_WS_RE = re.compile(r"\s+")
_JS_SHELL_RE = re.compile(
    r'<div[^>]+id=["\'](?:root|app|__next|__nuxt)["\'][^>]*>\s*</div>'
    r"|enable\s+javascript"
    r"|javascript\s+is\s+required"
    r"|please\s+turn\s+on\s+javascript"
    r"|__NEXT_DATA__",
    re.IGNORECASE,
)

_SE_SITES: dict[str, str] = {
    "stackoverflow.com": "stackoverflow",
    "www.stackoverflow.com": "stackoverflow",
    "superuser.com": "superuser",
    "serverfault.com": "serverfault",
    "askubuntu.com": "askubuntu",
}
_SE_Q_RE = re.compile(r"^/questions/(\d+)(?:/|$)")
_WIKI_HOST_RE = re.compile(r"^([a-z]{2,3}(?:-[a-z]+)?)\.wikipedia\.org$", re.IGNORECASE)
_WIKI_PATH_RE = re.compile(r"^/wiki/([^?#]+)$")
_GH_REPO_RE = re.compile(r"^/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/?$")
_SKIP_NEXT_KEYS = {"post_schema", "ld_json", "schema", "script", "css", "style", "meta"}

_BLOCKED_RESOURCE_TYPES = frozenset(
    {"image", "media", "font", "stylesheet", "websocket", "eventsource", "manifest", "other"}
)
_BLOCKED_AD_DOMAINS = (
    "doubleclick.net",
    "googlesyndication.com",
    "google-analytics.com",
    "googletagmanager.com",
    "facebook.net",
    "adservice.google.",
    "scorecardresearch.com",
    "hotjar.com",
    "clarity.ms",
    "amazon-adsystem.com",
)


def _collapse_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _extract_context(parent_text: str, anchor_text: str, max_len: int = 80) -> str:
    cleaned = _collapse_ws(parent_text)
    if len(cleaned) <= max_len:
        return cleaned
    if anchor_text:
        idx = cleaned.lower().find(anchor_text.lower())
        if idx >= 0:
            half = max((max_len - len(anchor_text)) // 2, 0)
            start = max(idx - half, 0)
            end = min(start + max_len, len(cleaned))
            start = max(end - max_len, 0)
            return cleaned[start:end].strip()
    return cleaned[:max_len].strip()


def extract_title(html: str) -> str:
    """Extract and sanitize the HTML document title."""
    if not html:
        return ""
    tree = HTMLParser(html)
    node = tree.css_first("title")
    return strip_invisible_unicode(_collapse_ws(node.text(deep=True))) if node else ""


def _selectolax_main_fallback(sanitized_html: str) -> str:
    """Fast ~1-6ms main/article extraction when trafilatura returns thin output."""
    if not sanitized_html:
        return ""
    tree = HTMLParser(sanitized_html)
    for selector in ("article", "main", "[role='main']", "#mw-content-text", "body"):
        node = tree.css_first(selector)
        if node is not None:
            txt = node.text(separator="\n", strip=True)
            if len(txt) >= 180:
                return strip_invisible_unicode(txt)
    return ""


def extract_next_data_html(raw_html: str) -> str:
    """Extract largest SSR article HTML fragment from <script id="__NEXT_DATA__"> before stripping scripts."""
    if "__NEXT_DATA__" not in raw_html:
        return ""
    tree = HTMLParser(raw_html)
    script = tree.css_first('script#__NEXT_DATA__')
    if script is None or not script.text():
        return ""
    try:
        data = json.loads(script.text())
    except Exception:
        return ""

    best = ""

    def _walk(obj: Any, key_name: str = "") -> None:
        nonlocal best
        if isinstance(obj, str):
            kl = key_name.lower()
            if any(skip in kl for skip in _SKIP_NEXT_KEYS):
                return
            if len(obj) > len(best) and ("<p" in obj or "<h1" in obj or "<h2" in obj or "<div" in obj):
                best = obj
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, str(k))
        elif isinstance(obj, list):
            for item in obj:
                _walk(item, key_name)

    _walk(data)
    return best


def extract_clean_text(html: str, url: str = "") -> str:
    """Sanitize hidden DOM nodes (incl. sup.reference) and extract structured Markdown via trafilatura."""
    if not html:
        return ""
    safe_html = sanitize_html_for_extraction(html)
    extracted = trafilatura.extract(
        safe_html,
        url=url or None,
        output_format="markdown",
        include_formatting=True,
        include_comments=False,
        include_tables=True,
        favor_recall=False,
        fast=True,
    )
    if extracted and len(extracted.strip()) >= 180:
        # Unescape trafilatura's Markdown underscore escapes (`spawn\_blocking` -> `spawn_blocking`).
        return strip_invisible_unicode(extracted.replace(r"\_", "_").strip())
    fallback = _selectolax_main_fallback(safe_html)
    if fallback:
        return fallback
    return strip_invisible_unicode(extracted.replace(r"\_", "_").strip()) if extracted else ""


def extract_links(html: str, base_url: str, depth: int = 0) -> list[LinkCandidate]:
    """Extract and resolve visible outbound HTML links with anchor and surrounding parent text."""
    if not html:
        return []
    tree = HTMLParser(sanitize_html_for_extraction(html))
    by_url: dict[str, LinkCandidate] = {}

    for node in tree.css("a[href]"):
        raw_href = (node.attributes.get("href") or "").strip()
        if not raw_href or raw_href.startswith(("#", "javascript:", "mailto:", "tel:", "data:")):
            continue
        resolved = urljoin(base_url, raw_href)
        if not is_html_url(resolved):
            continue
        norm = normalize_url(resolved)
        anchor = strip_invisible_unicode(_collapse_ws(node.text(deep=True, separator=" ")))[:200]
        parent = node.parent
        parent_text = parent.text(deep=True, separator=" ") if parent is not None else anchor
        context = strip_invisible_unicode(_extract_context(parent_text, anchor, max_len=80))

        existing = by_url.get(norm)
        if existing is None or (not existing.anchor_text and anchor):
            by_url[norm] = LinkCandidate(
                url=norm,
                anchor_text=anchor,
                context_snippet=context,
                depth=depth,
                parent_url=normalize_url(base_url),
            )

    return list(by_url.values())


def needs_browser_fallback(html: str, clean_text: str) -> bool:
    """Detect JS-shell / SPA pages that genuinely require Playwright rendering."""
    stripped = clean_text.strip()
    if _JS_SHELL_RE.search(html or ""):
        if len(stripped) < 600:
            return True
    has_script = "<script" in (html or "").lower()
    if has_script and len(stripped) < 180:
        return True
    if not stripped and has_script:
        return True
    return False


class DomainPoliteness:
    """Per-domain robots.txt cache and polite minimum request interval limiter."""

    def __init__(self, default_delay: float = 0.35, max_delay: float = 2.0) -> None:
        self.default_delay = default_delay
        self.max_delay = max_delay
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._crawl_delays: dict[str, float] = {}
        self._last_hit: dict[str, float] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def _get_lock(self, origin: str) -> asyncio.Lock:
        lock = self._locks.get(origin)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[origin] = lock
        return lock

    async def check_and_wait(
        self,
        url: str,
        session: AsyncSession,
        respect_robots: bool = True,
    ) -> bool:
        """Honor robots.txt Disallow/Crawl-delay and wait politely before requesting url."""
        parsed = urlparse(url)
        if is_loopback_host(parsed.hostname):
            return True

        origin = url_origin(url)
        lock = self._get_lock(origin)
        async with lock:
            if respect_robots and origin not in self._robots:
                parser: urllib.robotparser.RobotFileParser | None = None
                try:
                    resp = await session.get(f"{origin}/robots.txt", timeout=(1.5, 2.0), allow_redirects=False)
                    if resp.status_code == 200 and resp.text:
                        parser = urllib.robotparser.RobotFileParser()
                        parser.parse(resp.text.splitlines())
                        cd = parser.crawl_delay(USER_AGENT) or parser.crawl_delay("*")
                        if cd is not None:
                            self._crawl_delays[origin] = min(float(cd), self.max_delay)
                except Exception:
                    parser = None
                self._robots[origin] = parser

            parser = self._robots.get(origin)
            if respect_robots and parser is not None and not parser.can_fetch(USER_AGENT, url):
                return False

            delay = self._crawl_delays.get(origin, self.default_delay)
            last = self._last_hit.get(origin, 0.0)
            wait_for = delay - (time.monotonic() - last)
            if wait_for > 0:
                await asyncio.sleep(wait_for)
            self._last_hit[origin] = time.monotonic()
            return True


def _format_stackexchange_qa(q_item: dict[str, Any], answers: list[dict[str, Any]]) -> tuple[str, str]:
    """Sanitize and format StackExchange question + accepted/top answers into clean Markdown."""
    title = strip_invisible_unicode(str(q_item.get("title") or "").strip())
    parts: list[str] = []
    if title:
        parts.append(f"# {title}")

    q_body = str(q_item.get("body") or "")
    if q_body:
        q_clean = HTMLParser(sanitize_html_for_extraction(q_body)).text(separator="\n", strip=True)
        parts.append(f"## Question (score={q_item.get('score', 0)})\n{strip_invisible_unicode(q_clean)}")

    for idx, ans in enumerate(answers[:4], start=1):
        a_body = str(ans.get("body") or "")
        if not a_body:
            continue
        a_clean = HTMLParser(sanitize_html_for_extraction(a_body)).text(separator="\n", strip=True)
        accepted = " ACCEPTED" if ans.get("is_accepted") else ""
        parts.append(
            f"## Answer {idx}{accepted} (score={ans.get('score', 0)})\n{strip_invisible_unicode(a_clean)}"
        )

    return title, "\n\n".join(parts)


class HybridFetcher:
    """Fetches pages safely via cache, public JSON API fast-paths, __NEXT_DATA__, SSRF-guarded curl_cffi, and Playwright fallback."""

    def __init__(
        self,
        cache: SQLiteCache | None = None,
        use_playwright_fallback: bool = True,
        http_timeout: float | tuple[float, float] = (3.5, 8.0),
        browser_timeout_ms: int = 8000,
        respect_robots: bool = True,
        allowed_origins: set[str] | None = None,
        allow_pdf: bool = False,
    ) -> None:
        self.cache = cache
        self.use_playwright_fallback = use_playwright_fallback
        self.http_timeout = http_timeout
        self.browser_timeout_ms = browser_timeout_ms
        self.respect_robots = respect_robots
        self.allow_pdf = allow_pdf
        self.allowed_origins: set[str] = set(allowed_origins or ())
        self._politeness = DomainPoliteness()
        self._session: AsyncSession | None = None
        self._playwright: Any = None
        self._browser: Any = None
        self._browser_lock = asyncio.Lock()
        self._se_backoff_until: float = 0.0
        self._dead_origins: dict[str, float] = {}

    def _get_session(self) -> AsyncSession:
        if self._session is None:
            self._session = AsyncSession(impersonate="chrome")
        return self._session

    async def _ensure_browser(self) -> Any:
        async with self._browser_lock:
            if self._browser is None:
                from playwright.async_api import async_playwright

                self._playwright = await async_playwright().start()
                self._browser = await self._playwright.chromium.launch(headless=True)
            return self._browser

    async def _try_stackexchange_api(self, url: str) -> PageResult | None:
        """Fast-path for StackOverflow/StackExchange Q&A via public API v2.3 (bypasses 403)."""
        if time.monotonic() < self._se_backoff_until:
            return None
        parsed = urlparse(url)
        host = parsed.netloc.lower()
        site = _SE_SITES.get(host)
        if site is None and host.endswith(".stackexchange.com"):
            site = host.replace(".stackexchange.com", "")
        if not site:
            return None
        match = _SE_Q_RE.match(parsed.path)
        if not match:
            return None

        qid = match.group(1)
        q_url = f"https://api.stackexchange.com/2.3/questions/{qid}"
        a_url = f"https://api.stackexchange.com/2.3/questions/{qid}/answers"
        ok, _ = await validate_crawl_url(q_url, allowed_origins=self.allowed_origins)
        if not ok:
            return None

        session = self._get_session()
        params = {"site": site, "filter": "withbody"}
        ans_params = {"order": "desc", "sort": "votes", "site": site, "filter": "withbody", "pagesize": "5"}
        try:
            q_resp, a_resp = await asyncio.gather(
                session.get(q_url, params=params, timeout=(3.0, 5.0), allow_redirects=False),
                session.get(a_url, params=ans_params, timeout=(3.0, 5.0), allow_redirects=False),
            )
            if q_resp.status_code != 200:
                return None
            q_json = q_resp.json()
            backoff = q_json.get("backoff")
            if isinstance(backoff, (int, float)) and backoff > 0:
                self._se_backoff_until = time.monotonic() + float(backoff)
            q_items = q_json.get("items") or []
            if not q_items:
                return None
            a_items = a_resp.json().get("items") or [] if a_resp.status_code == 200 else []
            title, text = _format_stackexchange_qa(q_items[0], a_items)
            if not text:
                return None
            return PageResult(
                url=normalize_url(url),
                status_code=200,
                title=title,
                clean_text=text,
                links=[],
                fetched_via="http",
                error=None,
            )
        except Exception:
            return None

    async def _try_wikipedia_api(self, url: str) -> PageResult | None:
        """Fast-path for Wikipedia articles via Action API extracts (3.2x faster, 0 citation noise)."""
        parsed = urlparse(url)
        host_match = _WIKI_HOST_RE.match(parsed.netloc)
        if not host_match:
            return None
        path_match = _WIKI_PATH_RE.match(parsed.path)
        if not path_match:
            return None
        raw_title = unquote(path_match.group(1))
        # Skip non-article namespaces (Category:, Special:, Talk:, etc.).
        if ":" in raw_title and any(
            raw_title.lower().startswith(p)
            for p in ("special:", "talk:", "category:", "file:", "template:", "help:", "user:", "wikipedia:")
        ):
            return None

        lang = host_match.group(1).lower()
        api_url = f"https://{lang}.wikipedia.org/w/api.php"
        ok, _ = await validate_crawl_url(api_url, allowed_origins=self.allowed_origins)
        if not ok:
            return None

        session = self._get_session()
        try:
            resp = await session.get(
                api_url,
                params={
                    "action": "query",
                    "prop": "extracts",
                    "explaintext": "1",
                    "exsectionformat": "wiki",
                    "redirects": "1",
                    "titles": raw_title,
                    "format": "json",
                },
                headers={"User-Agent": USER_AGENT},
                timeout=(2.5, 5.0),
                allow_redirects=False,
            )
            if resp.status_code != 200:
                return None
            pages = resp.json().get("query", {}).get("pages", {}) or {}
            page_obj = next(iter(pages.values()), None)
            if not page_obj or "missing" in page_obj:
                return None
            extract = str(page_obj.get("extract") or "").strip()
            if len(extract) < 200:
                return None
            # Convert MediaWiki == Heading == markers into Markdown ## Heading.
            extract = re.sub(r"^===\s*(.+?)\s*===$", r"### \1", extract, flags=re.MULTILINE)
            extract = re.sub(r"^==\s*(.+?)\s*==$", r"## \1", extract, flags=re.MULTILINE)
            return PageResult(
                url=normalize_url(url),
                status_code=200,
                title=strip_invisible_unicode(str(page_obj.get("title") or raw_title)),
                clean_text=strip_invisible_unicode(extract),
                links=[],
                fetched_via="http",
                error=None,
            )
        except Exception:
            return None

    async def _try_github_readme_api(self, url: str) -> PageResult | None:
        """Fast-path for GitHub repository root pages returning raw README text."""
        parsed = urlparse(url)
        if parsed.netloc.lower() != "github.com":
            return None
        match = _GH_REPO_RE.match(parsed.path)
        if not match:
            return None
        owner, repo = match.group(1), match.group(2)
        if owner.lower() in {"features", "topics", "orgs", "marketplace", "explore", "settings"}:
            return None

        api_url = f"https://api.github.com/repos/{owner}/{repo}/readme"
        ok, _ = await validate_crawl_url(api_url, allowed_origins=self.allowed_origins)
        if not ok:
            return None

        session = self._get_session()
        try:
            resp = await session.get(
                api_url,
                headers={
                    "Accept": "application/vnd.github.raw+json",
                    "User-Agent": USER_AGENT,
                },
                timeout=(2.5, 5.0),
                allow_redirects=False,
            )
            if resp.status_code != 200 or len(resp.text or "") < 120:
                return None
            return PageResult(
                url=normalize_url(url),
                status_code=200,
                title=f"{owner}/{repo}",
                clean_text=strip_invisible_unicode(resp.text.strip()[:50_000]),
                links=[],
                fetched_via="http",
                error=None,
            )
        except Exception:
            return None

    async def _try_api_fast_path(self, url: str, allow_no_links: bool) -> PageResult | None:
        """Attempt SSRF-safe public JSON API fast-paths before raw HTML fetching."""
        # StackExchange always wins (bypasses 403 antibot).
        se = await self._try_stackexchange_api(url)
        if se is not None:
            return se
        # Wikipedia/GitHub fast-paths return clean text fast; skip only if caller must expand links.
        if allow_no_links:
            wiki = await self._try_wikipedia_api(url)
            if wiki is not None:
                return wiki
            gh = await self._try_github_readme_api(url)
            if gh is not None:
                return gh
        return None

    async def _fetch_http(self, url: str) -> tuple[int, str, str, str | None]:
        """Fetch with SSRF checks on every manual redirect hop and 1 retry on 429/502/503."""
        session = self._get_session()
        current_url = url
        redirects = 0
        retried_transient = False

        origin = url_origin(current_url)
        dead_until = self._dead_origins.get(origin, 0.0)
        if dead_until > time.monotonic():
            return 0, current_url, "", "origin_timeout_cached"

        while True:
            allowed, reason = await validate_crawl_url(current_url, allowed_origins=self.allowed_origins)
            if not allowed:
                return 0, current_url, "", reason

            if not await self._politeness.check_and_wait(
                current_url, session, respect_robots=self.respect_robots
            ):
                return 0, current_url, "", "robots_disallowed"

            try:
                parsed_cur = urlparse(current_url)
                accept_lang = (
                    "ru-RU,ru;q=0.9,en-US;q=0.7,en;q=0.6"
                    if parsed_cur.netloc.lower().endswith(".ru") or parsed_cur.netloc.lower().startswith("ru.")
                    else "en-US,en;q=0.9"
                )
                resp = await session.get(
                    current_url,
                    headers={"Accept-Language": accept_lang},
                    timeout=self.http_timeout,
                    allow_redirects=False,
                )
            except Exception as exc:
                msg = str(exc)
                if "timed out" in msg.lower() and "connection" in msg.lower():
                    self._dead_origins[url_origin(current_url)] = time.monotonic() + 300.0
                return 0, current_url, "", f"http_error: {exc}"

            status = int(resp.status_code)

            if status in {301, 302, 303, 307, 308}:
                loc = resp.headers.get("location")
                if not loc:
                    return status, current_url, "", f"http_status_{status}"
                redirects += 1
                if redirects > MAX_REDIRECTS:
                    return status, current_url, "", "too_many_redirects"
                current_url = urljoin(current_url, loc.strip())
                continue

            if status in {429, 502, 503} and not retried_transient:
                retried_transient = True
                backoff = min(1.5 + random.uniform(0.1, 0.6), 3.0)
                await asyncio.sleep(backoff)
                continue

            raw_text = resp.text or ""
            if len(raw_text.encode("utf-8", errors="ignore")) > MAX_HTML_BYTES:
                raw_text = raw_text[:MAX_HTML_BYTES]

            if status >= 400:
                if is_antibot_page(status, raw_text, ""):
                    return status, current_url, "", "blocked_antibot"
                return status, current_url, "", f"http_status_{status}"

            content_type = (resp.headers.get("content-type") or "").lower()
            if self.allow_pdf and (
                "application/pdf" in content_type or urlparse(current_url).path.lower().endswith(".pdf")
            ):
                return status, current_url, "__DEEPZERO_PDF__", None

            if content_type and not any(
                marker in content_type for marker in ("text/html", "application/xhtml", "text/plain")
            ):
                return status, current_url, "", f"non_html_content_type: {content_type}"

            return status, current_url, raw_text, None

    async def _fetch_browser(self, url: str) -> tuple[str, str | None]:
        """Render URL with Playwright Chromium blocking images/styles/fonts/ads and enforcing SSRF."""
        allowed, reason = await validate_crawl_url(url, allowed_origins=self.allowed_origins)
        if not allowed:
            return "", reason

        context = None
        try:
            browser = await self._ensure_browser()
            context = await browser.new_context(user_agent=USER_AGENT)
            page = await context.new_page()

            async def _route_guard(route: Any) -> None:
                req = route.request
                req_url = req.url
                if req.resource_type in _BLOCKED_RESOURCE_TYPES:
                    await route.abort()
                    return
                host = urlparse(req_url).netloc.lower()
                if any(ad in host for ad in _BLOCKED_AD_DOMAINS):
                    await route.abort()
                    return
                if req_url.startswith(("http://", "https://")):
                    ok, _ = await validate_crawl_url(req_url, allowed_origins=self.allowed_origins)
                    if not ok:
                        await route.abort()
                        return
                await route.continue_()

            await page.route("**/*", _route_guard)
            await page.goto(url, wait_until="domcontentloaded", timeout=self.browser_timeout_ms)
            await page.wait_for_timeout(400)
            # Adaptive lazy-content scroll: up to 3 fast steps, stop immediately if height plateaus.
            try:
                prev_height = int(await page.evaluate("document.body ? document.body.scrollHeight : 0"))
                for _ in range(3):
                    await page.evaluate("window.scrollTo(0, document.body ? document.body.scrollHeight : 0)")
                    await page.wait_for_timeout(250)
                    new_height = int(await page.evaluate("document.body ? document.body.scrollHeight : 0"))
                    if new_height <= prev_height:
                        break
                    prev_height = new_height
            except Exception:
                pass
            html = await page.content()
            return html[:MAX_HTML_BYTES], None
        except Exception as exc:
            return "", f"browser_error: {exc}"
        finally:
            if context is not None:
                await context.close()

    def _parse_html(
        self,
        url: str,
        status_code: int,
        html: str,
        depth: int,
        fetched_via: str,
    ) -> PageResult:
        title = extract_title(html)
        clean_text = extract_clean_text(html, url=url)
        links = extract_links(html, base_url=url, depth=depth + 1)

        # Recover SSR HTML embedded in <script id="__NEXT_DATA__"> before launching Playwright.
        if len(clean_text) < 300 and "__NEXT_DATA__" in html:
            ssr_html = extract_next_data_html(html)
            if ssr_html:
                ssr_text = extract_clean_text(ssr_html, url=url)
                if len(ssr_text) > len(clean_text):
                    clean_text = ssr_text
                ssr_links = extract_links(ssr_html, base_url=url, depth=depth + 1)
                if len(ssr_links) > len(links):
                    links = ssr_links

        error = "blocked_antibot" if is_antibot_page(status_code, html, clean_text) else None
        return PageResult(
            url=normalize_url(url),
            status_code=status_code,
            title=title,
            clean_text="" if error else clean_text,
            links=[] if error else links,
            fetched_via=fetched_via,  # type: ignore[arg-type]
            error=error,
        )

    async def fetch(
        self,
        url: str,
        depth: int = 0,
        use_cache: bool = True,
        need_links: bool = True,
    ) -> PageResult:
        """Fetch a page safely via cache, API fast-paths, SSRF-guarded HTTP, __NEXT_DATA__, or Playwright."""
        norm_url = normalize_url(url)
        if use_cache and self.cache is not None:
            cached = await self.cache.get(norm_url)
            if cached is not None:
                for link in cached.links:
                    link.depth = depth + 1
                return cached

        api_hit = await self._try_api_fast_path(norm_url, allow_no_links=not need_links)
        if api_hit is not None:
            if self.cache is not None:
                await self.cache.set(api_hit)
            return api_hit

        if self.allow_pdf and urlparse(norm_url).path.lower().endswith(".pdf"):
            session = self._get_session()
            allowed, reason = await validate_crawl_url(norm_url, allowed_origins=self.allowed_origins)
            if not allowed:
                return PageResult(url=norm_url, status_code=0, fetched_via="http", error=reason)
            try:
                head_resp = await session.head(norm_url, timeout=(3.0, 5.0), allow_redirects=True)
                status = int(head_resp.status_code)
                final_pdf = str(getattr(head_resp, "url", norm_url) or norm_url)
                ctype = (head_resp.headers.get("content-type") or "").lower()
                if status >= 400 and status not in {403, 405}:
                    return PageResult(url=norm_url, status_code=status, fetched_via="http", error=f"http_status_{status}")
                note = f" (content-type: {ctype})" if ctype else ""
                return PageResult(
                    url=normalize_url(final_pdf),
                    status_code=status,
                    title="PDF Document",
                    clean_text=f"Direct public PDF file discovered at {final_pdf}{note}.",
                    links=[],
                    fetched_via="http",
                )
            except Exception as exc:
                return PageResult(url=norm_url, status_code=0, fetched_via="http", error=f"http_error: {exc}")

        status, final_url, html, err = await self._fetch_http(norm_url)
        if err is not None:
            return PageResult(
                url=norm_url,
                status_code=status,
                fetched_via="http",
                error=err,
            )

        if html == "__DEEPZERO_PDF__":
            return PageResult(
                url=normalize_url(final_url),
                status_code=status,
                title="PDF Document",
                clean_text=f"Direct public PDF file discovered at {final_url} (HTTP {status}).",
                links=[],
                fetched_via="http",
            )

        result = self._parse_html(final_url, status, html, depth=depth, fetched_via="http")
        if (
            result.error is None
            and self.use_playwright_fallback
            and needs_browser_fallback(html, result.clean_text)
        ):
            rendered_html, browser_err = await self._fetch_browser(final_url)
            if browser_err is None and rendered_html:
                browser_result = self._parse_html(
                    final_url, status, rendered_html, depth=depth, fetched_via="browser"
                )
                if browser_result.error is None and len(browser_result.clean_text) >= len(result.clean_text):
                    result = browser_result
            elif not result.clean_text:
                result.error = browser_err

        if self.cache is not None and result.error is None:
            await self.cache.set(result)
            if normalize_url(final_url) != norm_url:
                await self.cache.set(result.model_copy(update={"url": norm_url}))

        return result

    async def close(self) -> None:
        """Close underlying HTTP session and Playwright browser if initialized."""
        if self._session is not None:
            await self._session.close()
            self._session = None
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._playwright is not None:
            await self._playwright.stop()
            self._playwright = None

    async def __aenter__(self) -> HybridFetcher:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()
