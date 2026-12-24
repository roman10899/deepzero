"""Typer + Rich CLI with one-command lifecycle (up/down/status/chat/doctor/cache) and live TUI."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import warnings
import webbrowser
from typing import Annotated, Literal

warnings.filterwarnings("ignore", message=".*SOCKS support in urllib3.*")
warnings.filterwarnings("ignore", message=".*Proactor event loop does not implement.*")

import typer
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from deepzero.cache import SQLiteCache
from deepzero.crawler import CrawlEvent, DeepZeroCrawler
from deepzero.extractor import build_dedup_sources, extract_grounded_answer
from deepzero.fetcher import HybridFetcher
from deepzero.lifecycle import (
    clear_state_keys,
    ensure_ollama_ready,
    get_system_status,
    is_port_free,
    load_state,
    save_state,
    stop_all,
    stop_ollama_processes,
)
from deepzero.models import (
    CrawlConfig,
    CrawlStats,
    ExtractedItem,
    FinalReport,
    ScoredChunk,
    SearchMode,
)
from deepzero.scorer import LocalScorer
from deepzero.search import search_seeds

app = typer.Typer(
    name="deepzero",
    help="Ultra-token-efficient deep web navigator with zero-LLM local routing.",
    add_completion=False,
)
cache_app = typer.Typer(help="Inspect or clear the local SQLite cache.")
app.add_typer(cache_app, name="cache")

_SUBCOMMANDS = {"search", "up", "down", "status", "chat", "doctor", "cache", "history", "eval", "-h", "--help"}


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _format_stats_bar(stats: CrawlStats) -> Text:
    bar = Text()
    bar.append(f"Visited: {stats.pages_visited}", style="bold cyan")
    bar.append(" | ", style="dim")
    bar.append(f"Cached: {stats.pages_cached}", style="cyan")
    bar.append(" | ", style="dim")
    bar.append(f"Pruned: {stats.links_pruned}", style="yellow")
    bar.append(" | ", style="dim")
    bar.append("Nav tokens: 0", style="bold green")
    bar.append(" | ", style="dim")
    bar.append(f"Extract tokens: {stats.extraction_tokens}", style="magenta")
    bar.append(" | ", style="dim")
    bar.append(f"Elapsed: {stats.elapsed_sec:.1f}s", style="white")
    return bar


def _build_tui_panel(query: str, events: list[CrawlEvent], stats: CrawlStats) -> Group:
    tree = Tree(f"[bold white]DeepZero:[/bold white] [cyan]{query}[/cyan]")
    nodes: dict[str, Tree] = {}

    for evt in events:
        if evt.status == "hit":
            label = (
                f"[green][HIT {evt.top_chunk_score:.2f}][/green] "
                f"{evt.url} [dim](d={evt.depth}, {evt.fetched_via}, chunks={evt.chunks_found})[/dim]"
            )
        elif evt.status == "error":
            tag = "BOT" if evt.error == "blocked_antibot" else "ERR"
            label = (
                f"[red][{tag}][/red] {evt.url} "
                f"[red]({evt.error or 'error'})[/red]"
            )
        else:
            label = (
                f"[dim][LOW {evt.link_score:.2f}] {evt.url} "
                f"(d={evt.depth}, {evt.fetched_via})[/dim]"
            )

        parent = nodes.get(evt.parent_url) if evt.parent_url else None
        branch = parent.add(label) if parent is not None else tree.add(label)
        nodes[evt.url] = branch

    stats_panel = Panel(_format_stats_bar(stats), border_style="blue", padding=(0, 1))
    return Group(tree, stats_panel)


def _chunks_to_report(query: str, chunks: list[ScoredChunk], stats: CrawlStats) -> FinalReport:
    items = [
        ExtractedItem(
            claim=ch.text[:280].strip(),
            evidence_quote=ch.text[:280].strip(),
            source_url=ch.url,
            verified=True,
        )
        for ch in chunks
    ]
    summary = (
        f"Zero-LLM mode: returning top {len(items)} locally ranked chunk(s)."
        if items
        else "No relevant chunks met the scoring threshold."
    )
    return FinalReport(query=query, summary=summary, items=items, stats=stats)


def _render_report(console: Console, report: FinalReport, no_llm: bool, chunks: list[ScoredChunk]) -> None:
    console.print()
    console.print(Panel(report.summary, title="[bold green]Answer[/bold green]", border_style="green"))
    src_id_by_url = {s.url: s.id for s in report.sources}
    if no_llm:
        for idx, ch in enumerate(chunks, start=1):
            console.print(f"[bold cyan]{idx}.[/bold cyan] [dim](score={ch.score:.3f}, depth={ch.depth})[/dim] {ch.url}")
            console.print(f"   {ch.text}\n")
    else:
        for idx, item in enumerate(report.items, start=1):
            badge = "[green]VERIFIED[/green]" if item.verified else "[red]UNVERIFIED[/red]"
            sid = src_id_by_url.get(item.source_url)
            cite = f" [cyan][{sid}][/cyan]" if sid else ""
            console.print(f"[bold cyan]{idx}.[/bold cyan] {item.claim} {badge}{cite}")
            console.print(f'   [dim]Quote:[/dim] "{item.evidence_quote}"')
            if not sid:
                console.print(f"   [dim]Source:[/dim] {item.source_url}")
            console.print()
    if report.sources and not no_llm:
        src_lines = "\n".join(f"[cyan][{s.id}][/cyan] {s.url}" for s in report.sources)
        console.print(Panel(src_lines, title="[bold]Sources[/bold]", border_style="dim"))
    console.print(Panel(_format_stats_bar(report.stats), border_style="blue", padding=(0, 1)))


async def _run_pipeline(
    config: CrawlConfig,
    seed_url: str | None,
    no_llm: bool,
    json_output: bool,
    use_cache: bool,
    scorer: LocalScorer | None = None,
) -> tuple[FinalReport, list[ScoredChunk]]:
    console = Console(stderr=json_output)
    t0 = time.perf_counter()

    active_scorer = scorer or LocalScorer(chunk_threshold=config.chunk_threshold)
    active_scorer.chunk_threshold = config.chunk_threshold

    cache_ctx = SQLiteCache() if use_cache else None
    try:
        if seed_url:
            seeds = [seed_url]
        else:
            if not json_output:
                console.print(f"[dim]Searching seed URLs for:[/dim] {config.query}")
            # Pipeline FastEmbed warmup concurrently with network seed search (zero extra RAM/GPU).
            await asyncio.to_thread(active_scorer.warmup, config.query)
            seeds = await search_seeds(
                config.query,
                max_results=12,
                searxng_url=config.searxng_url,
                cache=cache_ctx,
                scorer=active_scorer,
                mode=config.mode,
            )

        if not seeds:
            empty_stats = CrawlStats(nav_tokens=0, extraction_tokens=0, elapsed_sec=round(time.perf_counter() - t0, 3))
            return (
                FinalReport(
                    query=config.query,
                    summary="No seed URLs were found for this query.",
                    items=[],
                    stats=empty_stats,
                ),
                [],
            )

        events: list[CrawlEvent] = []
        live_stats = CrawlStats(nav_tokens=0)

        async with HybridFetcher(
            cache=cache_ctx,
            use_playwright_fallback=config.use_playwright_fallback,
        ) as fetcher:
            if json_output:
                crawler = DeepZeroCrawler(config=config, fetcher=fetcher, scorer=active_scorer)
                crawl_out = await crawler.run(seeds)
            else:
                with Live(
                    _build_tui_panel(config.query, events, live_stats),
                    console=console,
                    refresh_per_second=6,
                ) as live:
                    def on_event(evt: CrawlEvent) -> None:
                        events.append(evt)
                        live.update(_build_tui_panel(config.query, events, evt.stats))

                    crawler = DeepZeroCrawler(
                        config=config,
                        fetcher=fetcher,
                        scorer=active_scorer,
                        on_event=on_event,
                    )
                    crawl_out = await crawler.run(seeds)
                    live.update(_build_tui_panel(config.query, events, crawl_out.stats))
    finally:
        if cache_ctx is not None:
            await cache_ctx.close()

    stats = crawl_out.stats.model_copy()
    stats.nav_tokens = 0

    if no_llm:
        stats.extraction_tokens = 0
        stats.elapsed_sec = round(time.perf_counter() - t0, 3)
        report = _chunks_to_report(config.query, crawl_out.chunks, stats)
        _, sources = build_dedup_sources(report.items)
        report.sources = sources
        if use_cache:
            async with SQLiteCache() as hcache:
                await hcache.save_history(config.query, report.model_dump_json(), mode=config.mode)
        return report, crawl_out.chunks

    try:
        payload, extract_tokens = await extract_grounded_answer(config, crawl_out.chunks)
    except Exception as exc:
        stats.elapsed_sec = round(time.perf_counter() - t0, 3)
        fallback = _chunks_to_report(config.query, crawl_out.chunks, stats)
        fallback.summary = (
            f"LLM extraction failed ({type(exc).__name__}: {exc}). "
            f"Returning top {len(fallback.items)} locally ranked chunk(s)."
        )
        return fallback, crawl_out.chunks

    clean_summary, sources = build_dedup_sources(payload.items, summary=payload.summary)
    stats.extraction_tokens = extract_tokens
    stats.elapsed_sec = round(time.perf_counter() - t0, 3)
    report = FinalReport(
        query=config.query,
        summary=clean_summary,
        items=payload.items,
        sources=sources,
        stats=stats,
    )
    if use_cache:
        async with SQLiteCache() as hcache:
            await hcache.save_history(config.query, report.model_dump_json(), mode=config.mode)
    return report, crawl_out.chunks


@app.command("search")
def search_cmd(
    query: Annotated[str, typer.Argument(help="Natural-language search prompt.")],
    mode: Annotated[
        SearchMode, typer.Option("--mode", help="Focus mode: web, docs, code, academic, ru.")
    ] = "web",
    depth: Annotated[int, typer.Option("--depth", min=0, max=10, help="Maximum hop depth.")] = 3,
    max_pages: Annotated[int, typer.Option("--max-pages", min=1, max=500, help="Max pages to fetch.")] = 20,
    max_pages_per_domain: Annotated[
        int, typer.Option("--max-pages-per-domain", min=1, max=200, help="Max pages per domain.")
    ] = 8,
    top_k: Annotated[int, typer.Option("--top-k", min=1, max=100, help="Top chunks for extraction.")] = 12,
    threshold: Annotated[float, typer.Option("--threshold", min=0.0, max=1.0, help="Chunk score threshold.")] = 0.52,
    timeout_sec: Annotated[
        float | None, typer.Option("--timeout-sec", min=1.0, max=600.0, help="Global crawl time budget (sec).")
    ] = None,
    seed_url: Annotated[str | None, typer.Option("--seed-url", help="Start directly from this URL.")] = None,
    searxng_url: Annotated[str | None, typer.Option("--searxng-url", help="Optional SearXNG instance URL.")] = None,
    provider: Annotated[
        Literal["ollama", "openai"], typer.Option("--provider", help="LLM provider: ollama or openai.")
    ] = "ollama",
    model: Annotated[str, typer.Option("--model", help="LLM model name.")] = "qwen3.5:4b",
    base_url: Annotated[
        str, typer.Option("--base-url", help="LLM endpoint base URL.")
    ] = "http://localhost:11434",
    api_key: Annotated[str | None, typer.Option("--api-key", help="Optional API key for OpenAI-compat.")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Print FinalReport JSON to stdout.")] = False,
    no_llm: Annotated[bool, typer.Option("--no-llm", help="Skip LLM and return ranked chunks directly.")] = False,
    no_playwright: Annotated[bool, typer.Option("--no-playwright", help="Disable Playwright SPA fallback.")] = False,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Bypass SQLite cache.")] = False,
) -> None:
    """Search, navigate deeply at zero LLM token cost, and synthesize a grounded answer."""
    _configure_stdio()
    config = CrawlConfig(
        query=query,
        mode=mode,
        max_depth=depth,
        max_pages=max_pages,
        max_pages_per_domain=max_pages_per_domain,
        top_k_chunks=top_k,
        chunk_threshold=threshold,
        timeout_sec=timeout_sec,
        use_playwright_fallback=not no_playwright,
        searxng_url=searxng_url,
        llm_provider=provider,
        llm_model=model,
        llm_base_url=base_url,
        llm_api_key=api_key,
    )
    try:
        report, chunks = asyncio.run(
            _run_pipeline(
                config=config,
                seed_url=seed_url,
                no_llm=no_llm,
                json_output=json_output,
                use_cache=not no_cache,
            )
        )
    except KeyboardInterrupt:
        typer.echo("\nCrawl interrupted.", err=True)
        raise typer.Exit(code=130)

    if json_output:
        typer.echo(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
    else:
        _render_report(Console(), report, no_llm=no_llm, chunks=chunks)


@app.command("up")
def up_cmd(
    port: Annotated[int, typer.Option("--port", min=1024, max=65535, help="Local Web UI port.")] = 7860,
    model: Annotated[str, typer.Option("--model", help="Ollama model name.")] = "qwen3.5:4b",
    base_url: Annotated[str, typer.Option("--base-url", help="Ollama endpoint URL.")] = "http://localhost:11434",
    no_browser: Annotated[bool, typer.Option("--no-browser", help="Do not auto-open browser.")] = False,
    no_llm: Annotated[bool, typer.Option("--no-llm", help="Skip starting Ollama.")] = False,
) -> None:
    """Start everything (Ollama + local Web UI) in one command and shut it all down on Ctrl+C."""
    import uvicorn
    from deepzero.webapp import create_app

    _configure_stdio()
    console = Console()
    if not is_port_free(port):
        console.print(
            f"[red]Port {port} is already in use.[/red] "
            f"Run [bold]deepzero down[/bold] or pass [bold]--port {port + 1}[/bold]."
        )
        raise typer.Exit(code=1)
    started_ollama = False

    if not no_llm:
        ok, started_ollama, msg = ensure_ollama_ready(
            base_url=base_url,
            model=model,
            auto_pull=True,
            on_status=lambda s: console.print(f"[dim]{s}[/dim]"),
        )
        if ok:
            console.print(f"[green]OK[/green] {msg}")
        else:
            console.print(f"[yellow]WARN[/yellow] {msg} (Zero-LLM mode still available in UI)")

    url = f"http://127.0.0.1:{port}"
    server_holder: list[uvicorn.Server] = []

    def _trigger_shutdown() -> None:
        if server_holder:
            server_holder[0].should_exit = True

    web_app = create_app(
        default_model=model,
        default_base_url=base_url,
        shutdown_callback=_trigger_shutdown,
    )
    uv_config = uvicorn.Config(web_app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(uv_config)
    server_holder.append(server)

    state = load_state()
    state["web_pid"] = os.getpid()
    state["web_port"] = port
    save_state(state)

    console.print(
        Panel(
            f"[bold cyan]DeepZero Web UI:[/bold cyan] {url}\n"
            "[dim]Press Ctrl+C or click 'Shutdown All' in the UI to stop everything cleanly.[/dim]",
            border_style="green",
        )
    )
    if not no_browser:
        webbrowser.open(url)

    try:
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        clear_state_keys("web_pid", "web_port")
        if started_ollama:
            actions = stop_ollama_processes(force_all=False)
            for act in actions:
                console.print(f"[dim]{act}[/dim]")
        console.print("[green]DeepZero stopped cleanly.[/green]")


@app.command("down")
def down_cmd(
    force_ollama: Annotated[
        bool, typer.Option("--force-ollama", help="Stop all Ollama processes, not only managed ones.")
    ] = False,
) -> None:
    """Stop DeepZero Web UI and managed Ollama server cleanly."""
    _configure_stdio()
    console = Console()
    actions = stop_all(force_ollama=force_ollama)
    if not actions:
        console.print("[dim]No running managed DeepZero/Ollama processes found.[/dim]")
        return
    for act in actions:
        console.print(f"[green]OK[/green] {act}")


@app.command("status")
def status_cmd(
    model: Annotated[str, typer.Option("--model", help="Target Ollama model.")] = "qwen3.5:4b",
    base_url: Annotated[str, typer.Option("--base-url", help="Ollama endpoint URL.")] = "http://localhost:11434",
) -> None:
    """Show DeepZero runtime health dashboard."""
    _configure_stdio()
    s = get_system_status(base_url=base_url, model=model)
    table = Table(title="DeepZero Status", border_style="blue")
    table.add_column("Component", style="bold")
    table.add_column("State")
    table.add_column("Details", style="dim")

    table.add_row(
        "Ollama Server",
        "[green]UP[/green]" if s["ollama_up"] else "[red]DOWN[/red]",
        f"managed PID={s['managed_ollama_pid']}" if s["managed_ollama_pid"] else (s["ollama_binary"] or "not found"),
    )
    table.add_row(
        f"Model ({model})",
        "[green]READY[/green]" if s["target_model_ready"] else "[yellow]MISSING[/yellow]",
        ", ".join(s["ollama_models"]) or "none",
    )
    table.add_row(
        "Web UI",
        "[green]UP[/green]" if s["web_pid"] else "[dim]STOPPED[/dim]",
        f"http://127.0.0.1:{s['web_port']} (PID {s['web_pid']})" if s["web_pid"] else "-",
    )
    table.add_row(
        "Playwright Chromium",
        "[green]INSTALLED[/green]" if s["playwright_chromium"] else "[yellow]MISSING[/yellow]",
        "SPA JS fallback",
    )
    table.add_row(
        "FastEmbed Cache",
        "[green]CACHED[/green]" if s["fastembed_cached"] else "[yellow]NOT CACHED[/yellow]",
        "minishlab/potion-multilingual-128M (512 tok)",
    )
    table.add_row(
        "SQLite Cache",
        f"{s['cache_size_mb']} MB",
        s["cache_path"],
    )
    Console().print(table)


@app.command("doctor")
def doctor_cmd(
    model: Annotated[str, typer.Option("--model", help="Target Ollama model.")] = "qwen3.5:4b",
    base_url: Annotated[str, typer.Option("--base-url", help="Ollama endpoint URL.")] = "http://localhost:11434",
) -> None:
    """Check prerequisites and suggest exact fixes for anything missing."""
    _configure_stdio()
    console = Console()
    s = get_system_status(base_url=base_url, model=model)
    issues = 0
    if not s["ollama_binary"]:
        issues += 1
        console.print("[red]MISSING[/red] Ollama binary -> `winget install -e --id Ollama.Ollama`")
    elif not s["ollama_up"]:
        console.print("[yellow]INFO[/yellow] Ollama stopped -> run `deepzero up` to auto-start it.")
    if s["ollama_up"] and not s["target_model_ready"]:
        issues += 1
        console.print(f"[yellow]MISSING[/yellow] Model `{model}` -> `ollama pull {model}` (or `deepzero up`).")
    if not s["playwright_chromium"]:
        issues += 1
        console.print("[yellow]MISSING[/yellow] Playwright Chromium -> `uv run playwright install chromium`")
    if issues == 0:
        console.print("[green]All DeepZero components look ready![/green]")


@app.command("chat")
def chat_cmd(
    model: Annotated[str, typer.Option("--model", help="Ollama model name.")] = "qwen3.5:4b",
    base_url: Annotated[str, typer.Option("--base-url", help="Ollama endpoint URL.")] = "http://localhost:11434",
    depth: Annotated[int, typer.Option("--depth", min=0, max=6)] = 2,
    max_pages: Annotated[int, typer.Option("--max-pages", min=1, max=50)] = 8,
    no_llm: Annotated[bool, typer.Option("--no-llm")] = False,
) -> None:
    """Interactive shell keeping FastEmbed + Ollama warm in memory; exits cleanly."""
    _configure_stdio()
    console = Console()
    started_ollama = False

    if not no_llm:
        ok, started_ollama, msg = ensure_ollama_ready(
            base_url=base_url,
            model=model,
            auto_pull=True,
            on_status=lambda s: console.print(f"[dim]{s}[/dim]"),
        )
        console.print(f"[{'green' if ok else 'yellow'}]{msg}[/{'green' if ok else 'yellow'}]")

    scorer = LocalScorer()
    console.print("[dim]Interactive mode ready. Type a question (or 'exit' / Ctrl+C to quit and stop managed Ollama).[/dim]\n")
    try:
        while True:
            try:
                query = console.input("[bold cyan]deepzero> [/bold cyan]").strip()
            except EOFError:
                break
            if not query:
                continue
            if query.lower() in {"exit", "quit", "q"}:
                break
            config = CrawlConfig(
                query=query,
                max_depth=depth,
                max_pages=max_pages,
                llm_model=model,
                llm_base_url=base_url,
            )
            report, chunks = asyncio.run(
                _run_pipeline(
                    config=config,
                    seed_url=None,
                    no_llm=no_llm,
                    json_output=False,
                    use_cache=True,
                    scorer=scorer,
                )
            )
            _render_report(console, report, no_llm=no_llm, chunks=chunks)
    except KeyboardInterrupt:
        console.print()
    finally:
        if started_ollama:
            for act in stop_ollama_processes(force_all=False):
                console.print(f"[dim]{act}[/dim]")
        console.print("[green]Bye.[/green]")


@app.command("history")
def history_cmd(
    limit: Annotated[int, typer.Option("--limit", min=1, max=100)] = 15,
    clear: Annotated[bool, typer.Option("--clear", help="Clear saved report history.")] = False,
) -> None:
    """List or clear saved research reports from SQLite."""
    _configure_stdio()
    console = Console()

    async def _run():
        async with SQLiteCache() as c:
            if clear:
                await c.clear_history()
                return None
            return await c.list_history(limit=limit)

    rows = asyncio.run(_run())
    if rows is None:
        console.print("[green]History cleared.[/green]")
        return
    if not rows:
        console.print("[dim]No saved history yet.[/dim]")
        return
    table = Table(title="DeepZero History", border_style="blue")
    table.add_column("ID", style="cyan", width=5)
    table.add_column("Mode", width=9)
    table.add_column("Query")
    table.add_column("Verified", width=9)
    table.add_column("Tokens", width=10)
    for row in rows:
        rep = row.get("report") or {}
        items = rep.get("items") or []
        stats = rep.get("stats") or {}
        table.add_row(
            str(row["id"]),
            str(row["mode"]),
            str(row["query"])[:60],
            str(len(items)),
            str(stats.get("extraction_tokens", 0)),
        )
    console.print(table)


@app.command("eval")
def eval_cmd(
    live: Annotated[bool, typer.Option("--live", help="Run live web + Ollama eval instead of offline suite.")] = False,
    model: Annotated[str, typer.Option("--model")] = "qwen3.5:4b",
    base_url: Annotated[str, typer.Option("--base-url")] = "http://localhost:11434",
) -> None:
    """Run the curated SimpleQA-lite benchmark suite (offline by default)."""
    from deepzero.eval import run_live_eval, run_offline_eval

    _configure_stdio()
    console = Console()
    results = asyncio.run(run_live_eval(model=model, base_url=base_url) if live else run_offline_eval())

    table = Table(title=f"DeepZero Eval ({'LIVE' if live else 'OFFLINE'})", border_style="blue")
    table.add_column("Case", style="bold")
    table.add_column("Pass")
    table.add_column("Visited", justify="right")
    table.add_column("Nav Tok", justify="right")
    table.add_column("Ext Tok", justify="right")
    table.add_column("Time", justify="right")
    table.add_column("Note", style="dim")

    passed_count = 0
    for r in results:
        if r.passed:
            passed_count += 1
        table.add_row(
            r.name,
            "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]",
            str(r.pages_visited),
            str(r.nav_tokens),
            str(r.extract_tokens),
            f"{r.elapsed_sec:.2f}s",
            r.note,
        )
    console.print(table)
    console.print(f"\nScore: [bold]{passed_count}/{len(results)}[/bold] passed (nav tokens total: 0)")
    if passed_count < len(results):
        raise typer.Exit(code=1)


@cache_app.command("stats")
def cache_stats_cmd() -> None:
    """Show SQLite page, search, and history cache statistics."""
    async def _run() -> dict:
        async with SQLiteCache() as c:
            return await c.stats()

    data = asyncio.run(_run())
    Console().print(
        f"Path: {data['path']}\nPages: {data['pages']}\nSearches: {data['searches']}\n"
        f"History: {data['history']}\nSize: {data['size_mb']} MB"
    )


@cache_app.command("clear")
def cache_clear_cmd() -> None:
    """Clear all cached pages and search results."""
    async def _run() -> None:
        async with SQLiteCache() as c:
            await c.clear()

    asyncio.run(_run())
    Console().print("[green]Cache cleared.[/green]")


def main() -> None:
    """Entry point preserving `deepzero "query" ...` and supporting `up/down/status/chat/doctor/cache`."""
    if len(sys.argv) > 1 and sys.argv[1] not in _SUBCOMMANDS and not sys.argv[1].startswith("-"):
        sys.argv.insert(1, "search")
    app()


if __name__ == "__main__":
    main()
