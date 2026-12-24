"""Single-command local Web UI (Starlette + SSE) for DeepZero with clean shutdown."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator
from typing import Any, Literal

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

from deepzero.cache import SQLiteCache
from deepzero.crawler import CrawlEvent, DeepZeroCrawler
from deepzero.extractor import build_dedup_sources, extract_grounded_answer
from deepzero.fetcher import HybridFetcher
from deepzero.lifecycle import get_system_status, stop_ollama_processes
from deepzero.models import CrawlConfig, CrawlStats, ExtractedItem, FinalReport, SearchMode
from deepzero.scorer import LocalScorer
from deepzero.search import search_seeds

_INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DeepZero — Zero-Token Deep Web Navigator</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #121722;
    --panel-2: #171e2d;
    --border: #253047;
    --text: #e6ecf7;
    --muted: #8b9bb4;
    --accent: #38bdf8;
    --green: #34d399;
    --yellow: #fbbf24;
    --red: #f87171;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  .wrap { max-width: 1080px; margin: 0 auto; padding: 20px; }
  header {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
    padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 20px;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 20px; letter-spacing: -0.02em; }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--green); box-shadow: 0 0 12px var(--green); }
  .pills { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .pill {
    font-size: 12px; padding: 4px 10px; border-radius: 999px;
    background: var(--panel); border: 1px solid var(--border); color: var(--muted);
  }
  .pill.ok { color: var(--green); border-color: rgba(52,211,153,.35); }
  .pill.bad { color: var(--red); border-color: rgba(248,113,113,.35); }
  button {
    cursor: pointer; border: 1px solid var(--border); background: var(--panel-2); color: var(--text);
    padding: 8px 14px; border-radius: 10px; font-weight: 600; font-size: 13px; transition: 0.15s;
  }
  button:hover { border-color: var(--accent); }
  button.primary { background: linear-gradient(135deg, #0284c7, #2563eb); border-color: transparent; color: #fff; }
  button.primary:disabled { opacity: 0.55; cursor: not-allowed; }
  button.danger { background: rgba(248,113,113,.12); border-color: rgba(248,113,113,.35); color: var(--red); }
  button.danger:hover { background: rgba(248,113,113,.22); }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 16px; margin-bottom: 16px;
  }
  .search-row { display: flex; gap: 10px; flex-wrap: wrap; }
  input[type="text"], input[type="number"], select {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px; font-size: 14px; outline: none;
  }
  input[type="text"]:focus, select:focus { border-color: var(--accent); }
  #query { flex: 1; min-width: 240px; }
  .opts {
    display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-top: 12px;
    font-size: 13px; color: var(--muted);
  }
  .opts label { display: inline-flex; align-items: center; gap: 6px; }
  .opts input[type="number"] { width: 68px; padding: 6px 8px; }
  #seed { flex: 1; min-width: 220px; padding: 6px 10px; font-size: 13px; }
  .stats {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 10px; margin-bottom: 16px;
  }
  .stat {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 10px 12px;
  }
  .stat .k { font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
  .stat .v { font-size: 18px; font-weight: 700; margin-top: 2px; }
  .v.zero { color: var(--green); }
  .v.tok { color: var(--purple); }
  .grid { display: grid; grid-template-columns: 1.05fr 1fr; gap: 16px; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  h3 { margin: 0 0 12px 0; font-size: 14px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
  .event-list { display: flex; flex-direction: column; gap: 6px; max-height: 420px; overflow-y: auto; }
  .evt {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px;
    padding: 7px 10px; border-radius: 8px; background: var(--bg); border: 1px solid var(--border);
    word-break: break-all;
  }
  .badge {
    display: inline-block; font-size: 10px; font-weight: 700; padding: 1px 6px; border-radius: 5px; margin-right: 6px;
  }
  .b-hit { background: rgba(52,211,153,.16); color: var(--green); }
  .b-miss { background: rgba(139,155,180,.15); color: var(--muted); }
  .b-err { background: rgba(248,113,113,.16); color: var(--red); }
  .summary { font-size: 15px; line-height: 1.6; white-space: pre-wrap; margin-bottom: 14px; }
  .item {
    padding: 12px; border-radius: 10px; background: var(--bg); border: 1px solid var(--border); margin-bottom: 10px;
  }
  .item .claim { font-weight: 600; font-size: 14px; margin-bottom: 6px; }
  .item .quote {
    font-size: 12.5px; color: #c7d4ea; border-left: 2px solid var(--green); padding-left: 10px; margin: 6px 0;
  }
  .item a { font-size: 12px; color: var(--accent); text-decoration: none; word-break: break-all; }
  .item a:hover { text-decoration: underline; }
  .history { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
  .hist-chip { font-size: 12px; padding: 3px 9px; border-radius: 999px; background: var(--bg); border: 1px solid var(--border); color: var(--muted); cursor: pointer; }
  .hist-chip:hover { color: var(--text); border-color: var(--accent); }
  .muted { color: var(--muted); font-size: 13px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand"><span class="dot" id="statusDot"></span>DeepZero <span class="muted">Zero-Token Navigator</span></div>
    <div class="pills">
      <span class="pill" id="ollamaPill">Ollama: checking...</span>
      <span class="pill" id="cachePill">Cache: ...</span>
      <span class="pill ok">Nav tokens: 0</span>
      <button onclick="clearCache()">Clear Cache</button>
      <button class="danger" onclick="shutdownAll()">Shutdown All</button>
    </div>
  </header>

  <div class="card">
    <form class="search-row" onsubmit="runSearch(event)">
      <input id="query" type="text" placeholder="Ask anything (EN / RU)..." required />
      <button class="primary" id="goBtn" type="submit">Deep Search</button>
      <button class="danger" id="stopBtn" type="button" onclick="cancelSearch()" style="display:none">Stop</button>
    </form>
    <div class="opts">
      <select id="mode" title="Focus mode">
        <option value="web">Mode: web</option>
        <option value="docs">Mode: docs</option>
        <option value="code">Mode: code</option>
        <option value="academic">Mode: academic</option>
        <option value="ru">Mode: ru</option>
      </select>
      <input id="seed" type="text" placeholder="Optional seed URL (https://...)" />
      <label>Depth <input id="depth" type="number" min="0" max="6" value="2" /></label>
      <label>Max pages <input id="maxPages" type="number" min="1" max="50" value="8" /></label>
      <label>Timeout(s) <input id="timeoutSec" type="number" min="5" max="180" value="45" /></label>
      <label><input id="noLlm" type="checkbox" /> Zero-LLM only</label>
    </div>
    <div class="history" id="history"></div>
  </div>

  <div class="stats">
    <div class="stat"><div class="k">Visited</div><div class="v" id="sVisited">0</div></div>
    <div class="stat"><div class="k">Cached</div><div class="v" id="sCached">0</div></div>
    <div class="stat"><div class="k">Pruned</div><div class="v" id="sPruned">0</div></div>
    <div class="stat"><div class="k">Browser</div><div class="v" id="sBrowser">0</div></div>
    <div class="stat"><div class="k">Nav Tokens</div><div class="v zero" id="sNav">0</div></div>
    <div class="stat"><div class="k">Extract Tokens</div><div class="v tok" id="sExt">0</div></div>
    <div class="stat"><div class="k">Elapsed</div><div class="v" id="sTime">0.0s</div></div>
  </div>

  <div class="grid">
    <div class="card">
      <h3>Live Crawl Tree</h3>
      <div class="event-list" id="events"><div class="muted">Waiting for query...</div></div>
    </div>
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
        <h3 style="margin:0">Grounded Answer &amp; Verified Quotes</h3>
        <button id="copyBtn" type="button" onclick="copyMarkdown()" style="padding:4px 10px;font-size:12px;display:none">Copy Markdown</button>
      </div>
      <div id="answer"><div class="muted">Results will appear here with verbatim quote verification.</div></div>
    </div>
  </div>
</div>

<script>
const el = id => document.getElementById(id);
let lastReport = null;
let activeController = null;

function isSafeHttpUrl(url) {
  try {
    const u = new URL(url);
    return u.protocol === "http:" || u.protocol === "https:";
  } catch { return false; }
}

function reportToMarkdown(r) {
  if (!r) return "";
  const lines = ["## Summary", "", r.summary || "", ""];
  if (r.items && r.items.length) {
    lines.push("## Evidence & Citations", "");
    r.items.forEach((it, i) => {
      lines.push(`${i + 1}. **${it.claim}** (${it.verified ? "verified" : "unverified"})`);
      if (it.evidence_quote) lines.push(`   - Quote: "${it.evidence_quote}"`);
      if (it.source_url) lines.push(`   - Source: ${it.source_url}`);
    });
    lines.push("");
  }
  const s = r.stats || {};
  lines.push(`Visited: ${s.pages_visited ?? 0} | Cached: ${s.pages_cached ?? 0} | Pruned: ${s.links_pruned ?? 0} | Nav tokens: 0 | Extract tokens: ${s.extraction_tokens ?? 0} | Elapsed: ${(s.elapsed_sec ?? 0).toFixed(1)}s`);
  return lines.join("\n");
}

async function copyMarkdown() {
  if (!lastReport) return;
  await navigator.clipboard.writeText(reportToMarkdown(lastReport));
  const b = el("copyBtn");
  b.textContent = "Copied!";
  setTimeout(() => { b.textContent = "Copy Markdown"; }, 1500);
}

function cancelSearch() {
  if (activeController) {
    activeController.abort();
    activeController = null;
  }
}

async function loadHistory() {
  try {
    const r = await fetch("/api/history");
    const rows = await r.json();
    const box = el("history");
    box.innerHTML = "";
    rows.slice(0, 8).forEach(entry => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "hist-chip";
      b.textContent = `[${entry.mode}] ${entry.query}`;
      b.onclick = () => {
        el("query").value = entry.query;
        if (entry.report && entry.report.summary) renderReport(entry.report);
      };
      box.appendChild(b);
    });
  } catch {}
}

function saveHistory(_q) {
  loadHistory();
}

async function refreshStatus() {
  try {
    const r = await fetch("/api/status");
    const s = await r.json();
    const op = el("ollamaPill");
    if (s.ollama_up && s.target_model_ready) {
      op.textContent = "Ollama: ready"; op.className = "pill ok";
    } else if (s.ollama_up) {
      op.textContent = "Ollama: up (model missing)"; op.className = "pill";
    } else {
      op.textContent = "Ollama: offline"; op.className = "pill bad";
    }
    el("cachePill").textContent = `Cache: ${s.cache_size_mb} MB`;
  } catch {
    el("ollamaPill").textContent = "Server offline";
    el("ollamaPill").className = "pill bad";
  }
}

function updateStats(s) {
  if (!s) return;
  el("sVisited").textContent = s.pages_visited ?? 0;
  el("sCached").textContent = s.pages_cached ?? 0;
  el("sPruned").textContent = s.links_pruned ?? 0;
  el("sBrowser").textContent = s.browser_fallbacks ?? 0;
  el("sNav").textContent = 0;
  el("sExt").textContent = s.extraction_tokens ?? 0;
  el("sTime").textContent = `${(s.elapsed_sec ?? 0).toFixed(1)}s`;
}

function appendEvent(e) {
  const row = document.createElement("div");
  row.className = "evt";
  const badge = document.createElement("span");
  if (e.status === "hit") {
    badge.className = "badge b-hit";
    badge.textContent = `HIT ${(e.top_chunk_score ?? 0).toFixed(2)}`;
  } else if (e.status === "error") {
    badge.className = "badge b-err";
    badge.textContent = e.error === "blocked_antibot" ? "BOT-BLOCK" : "ERR";
  } else {
    badge.className = "badge b-miss";
    badge.textContent = "LOW";
  }
  row.appendChild(badge);
  const txt = document.createElement("span");
  txt.textContent = `${e.url} (d=${e.depth}, ${e.fetched_via}${e.chunks_found ? ", chunks=" + e.chunks_found : ""}${e.error ? ", " + e.error : ""})`;
  row.appendChild(txt);
  el("events").appendChild(row);
  el("events").scrollTop = el("events").scrollHeight;
}

function renderReport(report) {
  lastReport = report;
  el("copyBtn").style.display = "inline-block";
  const box = el("answer");
  box.innerHTML = "";
  const sum = document.createElement("div");
  sum.className = "summary";
  sum.textContent = report.summary || "";
  box.appendChild(sum);

  (report.items || []).forEach(it => {
    const d = document.createElement("div");
    d.className = "item";
    const c = document.createElement("div");
    c.className = "claim";
    const b = document.createElement("span");
    b.className = it.verified ? "badge b-hit" : "badge b-err";
    b.textContent = it.verified ? "VERIFIED" : "UNVERIFIED";
    c.appendChild(b);
    c.appendChild(document.createTextNode(it.claim));
    d.appendChild(c);
    if (it.evidence_quote) {
      const q = document.createElement("div");
      q.className = "quote";
      q.textContent = `"${it.evidence_quote}"`;
      d.appendChild(q);
    }
    if (it.source_url && isSafeHttpUrl(it.source_url)) {
      const a = document.createElement("a");
      a.href = it.source_url; a.target = "_blank"; a.rel = "noopener noreferrer";
      a.textContent = it.source_url;
      d.appendChild(a);
    }
    box.appendChild(d);
  });
  updateStats(report.stats);
}

async function runSearch(ev) {
  ev.preventDefault();
  const query = el("query").value.trim();
  if (!query) return;
  cancelSearch();
  activeController = new AbortController();
  lastReport = null;
  el("copyBtn").style.display = "none";
  saveHistory(query);
  el("goBtn").disabled = true;
  el("goBtn").textContent = "Searching...";
  el("stopBtn").style.display = "inline-block";
  el("events").innerHTML = "";
  el("answer").innerHTML = '<div class="muted">Navigating web at zero LLM token cost...</div>';
  updateStats({ pages_visited: 0, pages_cached: 0, links_pruned: 0, browser_fallbacks: 0, extraction_tokens: 0, elapsed_sec: 0 });

  const body = {
    query,
    mode: el("mode").value || "web",
    seed_url: el("seed").value.trim() || null,
    max_depth: parseInt(el("depth").value || "2", 10),
    max_pages: parseInt(el("maxPages").value || "8", 10),
    timeout_sec: parseFloat(el("timeoutSec").value || "45"),
    no_llm: el("noLlm").checked,
  };

  try {
    const resp = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: activeController.signal,
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n\n");
      buffer = lines.pop() || "";
      for (const block of lines) {
        if (!block.startsWith("data:")) continue;
        const msg = JSON.parse(block.slice(5).trim());
        if (msg.type === "status") {
          const s = document.createElement("div"); s.className = "muted"; s.textContent = msg.text;
          el("events").appendChild(s);
        } else if (msg.type === "crawl") {
          appendEvent(msg.event);
          updateStats(msg.event.stats);
        } else if (msg.type === "report") {
          renderReport(msg.report);
        } else if (msg.type === "error") {
          el("answer").innerHTML = "";
          const err = document.createElement("div"); err.style.color = "var(--red)"; err.textContent = msg.text;
          el("answer").appendChild(err);
        }
      }
    }
  } catch (err) {
    if (err.name === "AbortError") {
      el("answer").innerHTML = '<div class="muted">Search cancelled.</div>';
    } else {
      el("answer").textContent = "Error: " + err;
    }
  } finally {
    activeController = null;
    el("goBtn").disabled = false;
    el("goBtn").textContent = "Deep Search";
    el("stopBtn").style.display = "none";
    refreshStatus();
  }
}

async function clearCache() {
  await fetch("/api/cache/clear", { method: "POST" });
  refreshStatus();
}

async function shutdownAll() {
  if (!confirm("Stop DeepZero Web UI and managed Ollama server?")) return;
  let info = "DeepZero shut down cleanly.";
  try {
    const r = await fetch("/api/shutdown", { method: "POST" });
    const d = await r.json();
    if (d.message) info = d.message;
  } catch {}
  el("statusDot").style.background = "var(--red)";
  el("statusDot").style.boxShadow = "none";
  el("answer").innerHTML = "";
  const m = document.createElement("div"); m.className = "muted"; m.textContent = info;
  el("answer").appendChild(m);
}

loadHistory();
refreshStatus();
setInterval(refreshStatus, 8000);
</script>
</body>
</html>
"""


def _sse(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def create_app(
    default_model: str = "qwen3.5:4b",
    default_base_url: str = "http://localhost:11434",
    shutdown_callback: Any = None,
) -> Starlette:
    """Create the local DeepZero Starlette application."""
    scorer = LocalScorer()

    async def index(_request: Request) -> HTMLResponse:
        return HTMLResponse(_INDEX_HTML)

    async def status(_request: Request) -> JSONResponse:
        return JSONResponse(get_system_status(base_url=default_base_url, model=default_model))

    async def cache_clear(_request: Request) -> JSONResponse:
        async with SQLiteCache() as cache:
            await cache.clear()
        return JSONResponse({"ok": True})

    async def history_list(_request: Request) -> JSONResponse:
        async with SQLiteCache() as cache:
            rows = await cache.list_history(limit=12)
        return JSONResponse(rows)

    async def shutdown(_request: Request) -> JSONResponse:
        status_now = get_system_status(base_url=default_base_url, model=default_model)
        has_managed = status_now.get("managed_ollama_pid") is not None

        async def _do_shutdown() -> None:
            await asyncio.sleep(0.25)
            stop_ollama_processes(force_all=False)
            if shutdown_callback is not None:
                shutdown_callback()

        asyncio.create_task(_do_shutdown())
        msg = (
            "Web UI and managed Ollama stopped cleanly."
            if has_managed
            else "Web UI stopped. External Ollama was left running (use `dz.ps1 stop` to force)."
        )
        return JSONResponse({"ok": True, "message": msg})

    async def search_stream(request: Request) -> StreamingResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)  # type: ignore[return-value]

        query = str(body.get("query") or "").strip()
        if not query:
            return JSONResponse({"error": "Empty query"}, status_code=400)  # type: ignore[return-value]

        mode_raw = str(body.get("mode") or "web").lower()
        valid_modes = {"web", "docs", "code", "academic", "ru"}
        mode: SearchMode = mode_raw if mode_raw in valid_modes else "web"  # type: ignore[assignment]
        timeout_sec = body.get("timeout_sec")
        timeout_val = max(5.0, min(float(timeout_sec), 300.0)) if timeout_sec else 45.0
        seed_url = str(body.get("seed_url") or "").strip() or None
        max_depth = max(0, min(int(body.get("max_depth", 2)), 6))
        max_pages = max(1, min(int(body.get("max_pages", 8)), 50))
        no_llm = bool(body.get("no_llm", False))
        provider_raw = os.getenv("DEEPZERO_LLM_PROVIDER", "ollama").lower()
        provider: Literal["ollama", "openai"] = "openai" if provider_raw == "openai" else "ollama"

        config = CrawlConfig(
            query=query,
            mode=mode,
            max_depth=max_depth,
            max_pages=max_pages,
            timeout_sec=timeout_val,
            searxng_url=os.getenv("DEEPZERO_SEARXNG_URL") or None,
            llm_provider=provider,
            llm_model=os.getenv("DEEPZERO_LLM_MODEL", default_model),
            llm_base_url=os.getenv("DEEPZERO_LLM_BASE_URL", default_base_url),
            llm_api_key=os.getenv("DEEPZERO_LLM_API_KEY") or None,
        )

        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def _worker() -> None:
            t0 = time.perf_counter()
            try:
                async with SQLiteCache() as cache:
                    if seed_url:
                        seeds = [seed_url]
                    else:
                        await queue.put({"type": "status", "text": f"Running multi-provider RRF search for: {query}"})
                        await asyncio.to_thread(scorer.warmup, query)
                        seeds = await search_seeds(
                            query,
                            max_results=12,
                            searxng_url=config.searxng_url,
                            cache=cache,
                            scorer=scorer,
                            mode=config.mode,
                        )
                    if not seeds:
                        await queue.put(
                            {
                                "type": "report",
                                "report": FinalReport(
                                    query=query,
                                    summary="No seed URLs found. Try shorter keywords or specify a seed URL.",
                                    items=[],
                                    stats=CrawlStats(elapsed_sec=round(time.perf_counter() - t0, 3)),
                                ).model_dump(),
                            }
                        )
                        return

                    loop = asyncio.get_running_loop()

                    def on_event(evt: CrawlEvent) -> None:
                        loop.call_soon_threadsafe(
                            queue.put_nowait,
                            {
                                "type": "crawl",
                                "event": {
                                    "url": evt.url,
                                    "parent_url": evt.parent_url,
                                    "depth": evt.depth,
                                    "status": evt.status,
                                    "fetched_via": evt.fetched_via,
                                    "top_chunk_score": evt.top_chunk_score,
                                    "chunks_found": evt.chunks_found,
                                    "error": evt.error,
                                    "stats": evt.stats.model_dump(),
                                },
                            },
                        )

                    scorer.chunk_threshold = config.chunk_threshold
                    async with HybridFetcher(
                        cache=cache,
                        use_playwright_fallback=config.use_playwright_fallback,
                    ) as fetcher:
                        crawler = DeepZeroCrawler(
                            config=config,
                            fetcher=fetcher,
                            scorer=scorer,
                            on_event=on_event,
                        )
                        crawl_out = await crawler.run(seeds)

                stats = crawl_out.stats.model_copy()
                stats.nav_tokens = 0

                if no_llm:
                    items = [
                        ExtractedItem(
                            claim=ch.text[:280].strip(),
                            evidence_quote=ch.text[:280].strip(),
                            source_url=ch.url,
                            verified=True,
                        )
                        for ch in crawl_out.chunks
                    ]
                    stats.extraction_tokens = 0
                    stats.elapsed_sec = round(time.perf_counter() - t0, 3)
                    summary = (
                        f"Zero-LLM mode: top {len(items)} locally ranked chunk(s)."
                        if items
                        else "No relevant chunks met the scoring threshold."
                    )
                else:
                    await queue.put({"type": "status", "text": "Synthesizing grounded answer (single LLM shot)..."})
                    try:
                        payload, extract_tokens = await extract_grounded_answer(config, crawl_out.chunks)
                        summary = payload.summary
                        items = payload.items
                    except Exception as exc:
                        extract_tokens = 0
                        items = [
                            ExtractedItem(
                                claim=ch.text[:280].strip(),
                                evidence_quote=ch.text[:280].strip(),
                                source_url=ch.url,
                                verified=True,
                            )
                            for ch in crawl_out.chunks
                        ]
                        summary = (
                            f"LLM extraction unavailable ({type(exc).__name__}: {exc}). "
                            f"Returning top {len(items)} locally ranked chunk(s)."
                        )
                    stats.extraction_tokens = extract_tokens
                    stats.elapsed_sec = round(time.perf_counter() - t0, 3)

                clean_summary, sources = build_dedup_sources(items, summary=summary)
                final_report = FinalReport(
                    query=query,
                    summary=clean_summary,
                    items=items,
                    sources=sources,
                    stats=stats,
                )
                async with SQLiteCache() as hcache:
                    await hcache.save_history(query, final_report.model_dump_json(), mode=config.mode)
                await queue.put({"type": "report", "report": final_report.model_dump()})
            except Exception as exc:
                await queue.put({"type": "error", "text": f"{type(exc).__name__}: {exc}"})
            finally:
                await queue.put(None)

        worker_task = asyncio.create_task(_worker())

        async def _gen() -> AsyncIterator[bytes]:
            try:
                while True:
                    if await request.is_disconnected():
                        worker_task.cancel()
                        break
                    try:
                        msg = await asyncio.wait_for(queue.get(), timeout=0.5)
                    except TimeoutError:
                        continue
                    if msg is None:
                        break
                    yield _sse(msg)
            finally:
                if not worker_task.done():
                    worker_task.cancel()

        return StreamingResponse(_gen(), media_type="text/event-stream")

    return Starlette(
        routes=[
            Route("/", index),
            Route("/api/status", status),
            Route("/api/history", history_list),
            Route("/api/search", search_stream, methods=["POST"]),
            Route("/api/cache/clear", cache_clear, methods=["POST"]),
            Route("/api/shutdown", shutdown, methods=["POST"]),
        ]
    )
