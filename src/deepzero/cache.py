"""Async SQLite cache for pages and search seed queries in DeepZero."""

from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import aiosqlite

from deepzero.models import LinkCandidate, PageResult

DEFAULT_CACHE_PATH = Path.home() / ".cache" / "deepzero" / "cache.db"
DEFAULT_TTL_SECONDS = 86400  # 24 hours
DEFAULT_SEARCH_TTL_SECONDS = 3600  # 1 hour

_TRACKING_EXACT = {"fbclid", "gclid", "ref", "mc_cid", "mc_eid", "igshid"}


def normalize_url(url: str) -> str:
    """Normalize a URL by stripping fragments, tracking params, and trailing slashes."""
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    if scheme == "http" and netloc.endswith(":80"):
        netloc = netloc[:-3]
    elif scheme == "https" and netloc.endswith(":443"):
        netloc = netloc[:-4]

    path = parsed.path or "/"
    if len(path) > 1:
        path = path.rstrip("/") or "/"

    kept_params: list[tuple[str, str]] = []
    for k, v in parse_qsl(parsed.query, keep_blank_values=False):
        k_low = k.lower()
        if k_low.startswith("utm_") or k_low in _TRACKING_EXACT:
            continue
        kept_params.append((k, v))
    kept_params.sort()
    query = urlencode(kept_params)

    return urlunparse((scheme, netloc, path, "", query, ""))


class SQLiteCache:
    """Async SQLite cache mapping normalized URL -> PageResult and query -> seed URLs."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_CACHE_PATH,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        search_ttl_seconds: int = DEFAULT_SEARCH_TTL_SECONDS,
    ) -> None:
        self.db_path = Path(db_path)
        self.ttl_seconds = ttl_seconds
        self.search_ttl_seconds = search_ttl_seconds
        self._conn: aiosqlite.Connection | None = None

    async def _ensure_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = await aiosqlite.connect(str(self.db_path))
            await self._conn.execute("PRAGMA journal_mode=WAL")
            await self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pages (
                    url TEXT PRIMARY KEY,
                    status_code INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    clean_text TEXT NOT NULL,
                    links_json TEXT NOT NULL,
                    timestamp REAL NOT NULL
                )
                """
            )
            await self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS search_cache (
                    query_key TEXT PRIMARY KEY,
                    urls_json TEXT NOT NULL,
                    timestamp REAL NOT NULL
                )
                """
            )
            await self._conn.commit()
        return self._conn

    async def get(self, url: str) -> PageResult | None:
        """Fetch a cached PageResult if present and within TTL."""
        conn = await self._ensure_conn()
        norm = normalize_url(url)
        async with conn.execute(
            "SELECT status_code, title, clean_text, links_json, timestamp FROM pages WHERE url = ?",
            (norm,),
        ) as cursor:
            row = await cursor.fetchone()

        if row is None:
            return None

        status_code, title, clean_text, links_json, ts = row
        if (time.time() - float(ts)) > self.ttl_seconds:
            await conn.execute("DELETE FROM pages WHERE url = ?", (norm,))
            await conn.commit()
            return None

        try:
            raw_links = json.loads(links_json)
            links = [LinkCandidate.model_validate(item) for item in raw_links]
        except Exception:
            links = []

        return PageResult(
            url=norm,
            status_code=int(status_code),
            title=str(title),
            clean_text=str(clean_text),
            links=links,
            fetched_via="cache",
            error=None,
        )

    async def set(self, page: PageResult) -> None:
        """Store a successful PageResult in SQLite."""
        if page.error is not None or page.status_code <= 0:
            return
        conn = await self._ensure_conn()
        norm = normalize_url(page.url)
        links_json = json.dumps([link.model_dump() for link in page.links], ensure_ascii=False)
        await conn.execute(
            """
            INSERT INTO pages (url, status_code, title, clean_text, links_json, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(url) DO UPDATE SET
                status_code = excluded.status_code,
                title = excluded.title,
                clean_text = excluded.clean_text,
                links_json = excluded.links_json,
                timestamp = excluded.timestamp
            """,
            (norm, page.status_code, page.title, page.clean_text, links_json, time.time()),
        )
        await conn.commit()

    async def get_search(self, query: str) -> list[str] | None:
        """Fetch cached search seed URLs for a normalized query if within TTL."""
        conn = await self._ensure_conn()
        key = " ".join(query.strip().lower().split())
        async with conn.execute(
            "SELECT urls_json, timestamp FROM search_cache WHERE query_key = ?",
            (key,),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return None
        urls_json, ts = row
        if (time.time() - float(ts)) > self.search_ttl_seconds:
            await conn.execute("DELETE FROM search_cache WHERE query_key = ?", (key,))
            await conn.commit()
            return None
        try:
            data = json.loads(urls_json)
            return [str(u) for u in data if isinstance(u, str)]
        except Exception:
            return None

    async def set_search(self, query: str, urls: list[str]) -> None:
        """Cache non-empty search seed URLs."""
        if not urls:
            return
        conn = await self._ensure_conn()
        key = " ".join(query.strip().lower().split())
        await conn.execute(
            """
            INSERT INTO search_cache (query_key, urls_json, timestamp)
            VALUES (?, ?, ?)
            ON CONFLICT(query_key) DO UPDATE SET
                urls_json = excluded.urls_json,
                timestamp = excluded.timestamp
            """,
            (key, json.dumps(urls, ensure_ascii=False), time.time()),
        )
        await conn.commit()

    async def stats(self) -> dict[str, int | float | str]:
        """Return cache counts and file size."""
        conn = await self._ensure_conn()
        async with conn.execute("SELECT COUNT(*) FROM pages") as c1:
            pages = int((await c1.fetchone() or (0,))[0])
        async with conn.execute("SELECT COUNT(*) FROM search_cache") as c2:
            searches = int((await c2.fetchone() or (0,))[0])
        size_mb = round(self.db_path.stat().st_size / (1024 * 1024), 2) if self.db_path.exists() else 0.0
        return {
            "path": str(self.db_path),
            "pages": pages,
            "searches": searches,
            "size_mb": size_mb,
        }

    async def clear(self) -> None:
        """Delete all cached pages and search entries."""
        conn = await self._ensure_conn()
        await conn.execute("DELETE FROM pages")
        await conn.execute("DELETE FROM search_cache")
        await conn.commit()

    async def close(self) -> None:
        """Close the SQLite connection if open."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def __aenter__(self) -> SQLiteCache:
        await self._ensure_conn()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()
