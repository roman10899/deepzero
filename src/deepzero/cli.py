"""Typer + Rich CLI: zero-arg interactive REPL, fast/deep presets, live crawl tree, and lifecycle."""

from __future__ import annotations

import asyncio
import json
import sys
import time
import warnings
from typing import Annotated, Literal

warnings.filterwarnings("ignore", message=".*SOCKS support in urllib3.*")
warnings.filterwarnings("ignore", message=".*Proactor event loop does not implement.*")

import typer
from rich.console import Console, Group
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from deepzero.cache import SQLiteCache
from deepzero.crawler import CrawlEvent, DeepZeroCrawler
from deepzero.extractor import build_dedup_sources, extract_grounded_answer
from deepzero.fetcher import HybridFetcher
from deepzero.lifecycle import (
    ensure_ollama_ready,
    get_system_status,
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
from deepzero.search import query_requests_pdf, search_seeds

app = typer.Typer(
    name="deepzero",
    help="Ultra-token-efficient deep web navigator with zero-LLM local routing.",
    add_completion=False,
)
cache_app = typer.Typer(help="Inspect or clear the local SQLite cache.")
app.add_typer(cache_app, name="cache")

_SUBCOMMANDS = {
    "search",
    "deep",
    "fast",
    "down",
    "stop",
    "status",
    "chat",
    "doctor",
    "cache",
    "history",
    "eval",
    "-h",
    "--help",
}
_VALID_MODES: set[str] = {"web", "docs", "code", "academic", "ru"}


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _rich_link(url: str) -> str:
    safe_url = escape(url)
    return f"[link={safe_url}]{safe_url}[/link]"


def _format_stats_bar(stats: CrawlStats) -> Text:
    bar = Text()
    bar.append(f"Visited: {stats.pages_visited}", style="bold cyan")
    bar.append(" | ", style="dim")
    bar.append(f"Cached: {stats.pages_cached}", style="cyan")
    bar.append(" | ", style="dim")
    bar.append(f"Pruned: {stats.links_pruned}", style="yellow")
    bar.append(" | ", style="dim")
    bar.append("Nav tok: 0", style="bold green")
    bar.append(" | ", style="dim")
    bar.append(f"Ext tok: {stats.extraction_tokens}", style="magenta")
    bar.append(" | ", style="dim")
    bar.append(f"{stats.elapsed_sec:.1f}s", style="white")
    return bar


def _build_tui_panel(query: str, events: list[CrawlEvent], stats: CrawlStats) -> Group:
    tree = Tree(f"[bold white]DeepZero:[/bold white] [cyan]{escape(query)}[/cyan]")
    nodes: dict[str, Tree] = {}

    for evt in events:
        if evt.status == "hit":
            label = (
                f"[green][HIT {evt.top_chunk_score:.2f}][/green] "
                f"{escape(evt.url)} [dim](d={evt.depth}, {evt.fetched_via}, chunks={evt.chunks_found})[/dim]"
            )
        elif evt.status == "error":
            tag = "BOT" if evt.error == "blocked_antibot" else "ERR"
            label = (
                f"[red][{tag}][/red] {escape(evt.url)} "
                f"[red]({escape(evt.error or 'error')})[/red]"
            )
        else:
            label = (
                f"[dim][LOW {evt.link_score:.2f}] {escape(evt.url)} "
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


_LAST_DROPPED: list[tuple[str, str]] = []
_LAST_OTHER_HITS: list[str] = []


def _render_dropped(console: Console, dropped: list[tuple[str, str]], limit: int = 25) -> None:
    if not dropped:
        console.print("[dim]No dropped or errored URLs recorded yet.[/dim]")
        return
    table = Table(title=f"Dropped / Errored URLs (showing {min(len(dropped), limit)}/{len(dropped)})", border_style="yellow")
    table.add_column("Reason", style="yellow", width=22)
    table.add_column("URL")
    for url, reason in dropped[:limit]:
        table.add_row(escape(reason[:22]), _rich_link(url))
    console.print(table)


def _render_report(
    console: Console,
    report: FinalReport,
    no_llm: bool,
    chunks: list[ScoredChunk],
    other_hits: list[str] | None = None,
    show_dropped: bool = False,
) -> None:
    console.print()
    console.print(Panel(escape(report.summary), title="[bold green]Answer[/bold green]", border_style="green"))
    src_id_by_url = {s.url: s.id for s in report.sources}
    if no_llm:
        for idx, ch in enumerate(chunks, start=1):
            console.print(
                f"[bold cyan]{idx}.[/bold cyan] [dim](score={ch.score:.3f}, depth={ch.depth})[/dim] {_rich_link(ch.url)}"
            )
            console.print(f"   {escape(ch.text)}\n")
    else:
        for idx, item in enumerate(report.items, start=1):
            badge = "[green]VERIFIED[/green]" if item.verified else "[red]UNVERIFIED[/red]"
            sid = src_id_by_url.get(item.source_url)
            cite = f" [cyan][{sid}][/cyan]" if sid else ""
            console.print(f"[bold cyan]{idx}.[/bold cyan] {escape(item.claim)} {badge}{cite}")
            console.print(f'   [dim]Quote:[/dim] "{escape(item.evidence_quote)}"')
            if not sid:
                console.print(f"   [dim]Source:[/dim] {_rich_link(item.source_url)}")
            console.print()
    if report.sources and not no_llm:
        src_lines = "\n".join(f"[cyan][{s.id}][/cyan] {_rich_link(s.url)}" for s in report.sources)
        console.print(Panel(src_lines, title="[bold]Sources[/bold]", border_style="dim"))
    if other_hits and not no_llm:
        extra_lines = "\n".join(f"[dim]•[/dim] {_rich_link(u)}" for u in other_hits[:6])
        console.print(Panel(extra_lines, title="[bold]Other relevant pages found[/bold]", border_style="dim"))
    console.print(Panel(_format_stats_bar(report.stats), border_style="blue", padding=(0, 1)))
    if show_dropped:
        _render_dropped(console, _LAST_DROPPED)


async def _run_pipeline(
    config: CrawlConfig,
    seed_url: str | None,
    no_llm: bool,
    json_output: bool,
    use_cache: bool,
    scorer: LocalScorer | None = None,
    allow_early_stop: bool = True,
    bypass_search_cache: bool = False,
    max_seeds: int = 12,
    explore_ratio: float = 0.0,
    max_context_chars: int = 6_000,
    http_timeout: tuple[float, float] = (3.5, 8.0),
) -> tuple[FinalReport, list[ScoredChunk]]:
    global _LAST_DROPPED, _LAST_OTHER_HITS
    console = Console(stderr=json_output)
    t0 = time.perf_counter()
    wants_pdf = query_requests_pdf(config.query)

    active_scorer = scorer or LocalScorer(chunk_threshold=config.chunk_threshold)
    active_scorer.chunk_threshold = config.chunk_threshold

    cache_ctx = SQLiteCache() if use_cache else None
    try:
        if seed_url:
            seeds = [seed_url]
        else:
            if not json_output:
                hint = " [dim](PDF intent detected)[/dim]" if wants_pdf else ""
                console.print(f"[dim]Searching seed URLs for:[/dim] {escape(config.query)}{hint}")
            # Pipeline FastEmbed warmup concurrently with network seed search (zero extra RAM/GPU).
            await asyncio.to_thread(active_scorer.warmup, config.query)
            seeds = await search_seeds(
                config.query,
                max_results=max_seeds,
                searxng_url=config.searxng_url,
                cache=cache_ctx,
                scorer=active_scorer,
                mode=config.mode,
                bypass_cache=bypass_search_cache,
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
            http_timeout=http_timeout,
            allow_pdf=wants_pdf,
        ) as fetcher:
            if json_output:
                crawler = DeepZeroCrawler(
                    config=config,
                    fetcher=fetcher,
                    scorer=active_scorer,
                    allow_early_stop=allow_early_stop,
                    allow_pdf=wants_pdf,
                    explore_ratio=explore_ratio,
                )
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
                        allow_early_stop=allow_early_stop,
                        allow_pdf=wants_pdf,
                        explore_ratio=explore_ratio,
                        on_event=on_event,
                    )
                    crawl_out = await crawler.run(seeds)
                    live.update(_build_tui_panel(config.query, events, crawl_out.stats))
    finally:
        if cache_ctx is not None:
            await cache_ctx.close()

    _LAST_DROPPED = list(crawl_out.dropped)
    stats = crawl_out.stats.model_copy()
    stats.nav_tokens = 0

    if no_llm:
        stats.extraction_tokens = 0
        stats.elapsed_sec = round(time.perf_counter() - t0, 3)
        report = _chunks_to_report(config.query, crawl_out.chunks, stats)
        _, sources = build_dedup_sources(report.items)
        report.sources = sources
        _LAST_OTHER_HITS = []
        if use_cache:
            async with SQLiteCache() as hcache:
                await hcache.save_history(config.query, report.model_dump_json(), mode=config.mode)
        return report, crawl_out.chunks

    try:
        payload, extract_tokens = await extract_grounded_answer(
            config,
            crawl_out.chunks,
            max_context_chars=max_context_chars,
            max_per_domain=3,
        )
    except Exception as exc:
        stats.elapsed_sec = round(time.perf_counter() - t0, 3)
        fallback = _chunks_to_report(config.query, crawl_out.chunks, stats)
        fallback.summary = (
            f"LLM extraction failed ({type(exc).__name__}: {exc}). "
            f"Returning top {len(fallback.items)} locally ranked chunk(s)."
        )
        _LAST_OTHER_HITS = []
        return fallback, crawl_out.chunks

    clean_summary, sources = build_dedup_sources(payload.items, summary=payload.summary)
    cited_urls = {s.url.rstrip("/") for s in sources}
    other_hits: list[str] = []
    seen_other: set[str] = set()
    for ch in crawl_out.chunks:
        key = ch.url.rstrip("/")
        if key not in cited_urls and key not in seen_other:
            seen_other.add(key)
            other_hits.append(ch.url)
    _LAST_OTHER_HITS = other_hits[:8]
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


def _execute_search(
    *,
    query: str,
    mode: SearchMode = "web",
    depth: int = 3,
    max_pages: int = 20,
    max_pages_per_domain: int = 8,
    top_k: int = 12,
    threshold: float = 0.52,
    timeout_sec: float | None = None,
    seed_url: str | None = None,
    searxng_url: str | None = None,
    provider: Literal["ollama", "openai"] = "ollama",
    model: str = "qwen3.5:4b",
    base_url: str = "http://localhost:11434",
    api_key: str | None = None,
    json_output: bool = False,
    no_llm: bool = False,
    no_playwright: bool = False,
    no_cache: bool = False,
    keep_ollama: bool = False,
    allow_early_stop: bool = True,
    bypass_search_cache: bool = False,
    max_seeds: int = 12,
    explore_ratio: float = 0.0,
    max_context_chars: int = 6_000,
    http_timeout: tuple[float, float] = (3.5, 8.0),
    show_dropped: bool = False,
) -> None:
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
    started_ollama = False
    effective_no_llm = no_llm
    console = Console(stderr=json_output)

    if not effective_no_llm and provider == "ollama":
        ok, started_ollama, msg = ensure_ollama_ready(
            base_url=base_url,
            model=model,
            auto_pull=True,
            on_status=lambda s: console.print(f"[dim]{escape(s)}[/dim]") if not json_output else None,
        )
        if not ok:
            effective_no_llm = True
            if not json_output:
                console.print(
                    f"[yellow]WARN[/yellow] {escape(msg)} Falling back to zero-LLM mode."
                )

    try:
        report, chunks = asyncio.run(
            _run_pipeline(
                config=config,
                seed_url=seed_url,
                no_llm=effective_no_llm,
                json_output=json_output,
                use_cache=not no_cache,
                allow_early_stop=allow_early_stop,
                bypass_search_cache=bypass_search_cache,
                max_seeds=max_seeds,
                explore_ratio=explore_ratio,
                max_context_chars=max_context_chars,
                http_timeout=http_timeout,
            )
        )
    except KeyboardInterrupt:
        typer.echo("\nCrawl interrupted.", err=True)
        raise typer.Exit(code=130)
    finally:
        if started_ollama and not keep_ollama:
            stop_ollama_processes(force_all=False)

    if json_output:
        typer.echo(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
    else:
        _render_report(
            Console(),
            report,
            no_llm=effective_no_llm,
            chunks=chunks,
            other_hits=_LAST_OTHER_HITS,
            show_dropped=show_dropped,
        )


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
    keep_ollama: Annotated[bool, typer.Option("--keep-ollama", help="Leave auto-started Ollama running after exit.")] = False,
    show_dropped: Annotated[bool, typer.Option("--show-dropped", help="Show pruned/errored URLs and reasons.")] = False,
) -> None:
    """Search, navigate deeply at zero LLM token cost, and synthesize a grounded answer."""
    _execute_search(
        query=query,
        mode=mode,
        depth=depth,
        max_pages=max_pages,
        max_pages_per_domain=max_pages_per_domain,
        top_k=top_k,
        threshold=threshold,
        timeout_sec=timeout_sec,
        seed_url=seed_url,
        searxng_url=searxng_url,
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
        json_output=json_output,
        no_llm=no_llm,
        no_playwright=no_playwright,
        no_cache=no_cache,
        keep_ollama=keep_ollama,
        show_dropped=show_dropped,
    )


@app.command("deep")
def deep_preset_cmd(
    query: Annotated[str, typer.Argument(help="Deep search prompt (depth=4, 20 pages, UCB1 + RM3, 75s budget).")],
    mode: Annotated[SearchMode, typer.Option("--mode", help="Focus mode.")] = "web",
    seed_url: Annotated[str | None, typer.Option("--seed-url", help="Start directly from this URL.")] = None,
    timeout_sec: Annotated[float, typer.Option("--timeout-sec", min=1.0, max=600.0)] = 60.0,
    json_output: Annotated[bool, typer.Option("--json")] = False,
    no_llm: Annotated[bool, typer.Option("--no-llm")] = False,
    keep_ollama: Annotated[bool, typer.Option("--keep-ollama")] = False,
    show_dropped: Annotated[bool, typer.Option("--show-dropped", help="Show pruned/errored URLs and reasons.")] = False,
) -> None:
    """Preset: thorough multi-hop search with auto-Ollama, UCB1 exploration, RM3 expansion."""
    _execute_search(
        query=query,
        mode=mode,
        depth=4,
        max_pages=20,
        max_pages_per_domain=4,
        top_k=18,
        threshold=0.42,
        timeout_sec=max(timeout_sec, 75.0),
        seed_url=seed_url,
        json_output=json_output,
        no_llm=no_llm,
        keep_ollama=keep_ollama,
        allow_early_stop=False,
        bypass_search_cache=True,
        max_seeds=20,
        explore_ratio=0.18,
        max_context_chars=9_500,
        http_timeout=(6.0, 12.0),
        show_dropped=show_dropped,
    )


@app.command("fast")
def fast_preset_cmd(
    query: Annotated[str, typer.Argument(help="Instant zero-LLM search prompt (0 tokens).")],
    mode: Annotated[SearchMode, typer.Option("--mode", help="Focus mode.")] = "web",
    seed_url: Annotated[str | None, typer.Option("--seed-url", help="Start directly from this URL.")] = None,
    timeout_sec: Annotated[float, typer.Option("--timeout-sec", min=1.0, max=600.0)] = 25.0,
    json_output: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Preset: instant zero-LLM retrieval returning top ranked chunks."""
    _execute_search(
        query=query,
        mode=mode,
        depth=1,
        max_pages=6,
        timeout_sec=timeout_sec,
        seed_url=seed_url,
        json_output=json_output,
        no_llm=True,
    )


@app.command("stop")
def stop_cmd() -> None:
    """Stop all Ollama processes cleanly (alias for `down --force-ollama`)."""
    _execute_down(force_ollama=True)


def _execute_down(force_ollama: bool = False) -> None:
    _configure_stdio()
    console = Console()
    actions = stop_all(force_ollama=force_ollama)
    if not actions:
        console.print("[dim]No running managed Ollama processes found.[/dim]")
        return
    for act in actions:
        console.print(f"[green]OK[/green] {act}")


@app.command("down")
def down_cmd(
    force_ollama: Annotated[
        bool, typer.Option("--force-ollama", help="Stop all Ollama processes, not only managed ones.")
    ] = False,
) -> None:
    """Stop managed Ollama server cleanly."""
    _execute_down(force_ollama=force_ollama)


def _render_status_table(console: Console, base_url: str, model: str) -> None:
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
    console.print(table)


@app.command("status")
def status_cmd(
    model: Annotated[str, typer.Option("--model", help="Target Ollama model.")] = "qwen3.5:4b",
    base_url: Annotated[str, typer.Option("--base-url", help="Ollama endpoint URL.")] = "http://localhost:11434",
) -> None:
    """Show DeepZero runtime health dashboard."""
    _configure_stdio()
    _render_status_table(Console(), base_url=base_url, model=model)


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
        console.print(
            "[yellow]MISSING[/yellow] Ollama (optional) -> install from https://ollama.com "
            "or run zero-LLM mode: [bold]dz fast \"your query\"[/bold]"
        )
    elif not s["ollama_up"]:
        console.print("[dim]INFO[/dim] Ollama stopped (auto-starts on `dz` / `dz \"query\"` and stops on exit).")
    if s["ollama_up"] and not s["target_model_ready"]:
        issues += 1
        console.print(f"[yellow]MISSING[/yellow] Model `{model}` -> `ollama pull {model}` (auto-pulls on first `dz`).")
    if not s["playwright_chromium"]:
        issues += 1
        console.print("[yellow]MISSING[/yellow] Playwright Chromium (optional) -> `uv run playwright install chromium`")
    if issues == 0:
        console.print("[green]All DeepZero components look ready![/green]")


def _print_chat_help(console: Console) -> None:
    console.print(
        Panel(
            "[cyan]/fast <query>[/cyan]   Instant zero-LLM retrieval (0 tokens, depth=1, 6 pages)\n"
            "[cyan]/deep <query>[/cyan]   Thorough multi-hop search (depth=3, 15 pages, 60s)\n"
            "[cyan]/mode <name>[/cyan]    Switch default mode: web | docs | code | academic | ru\n"
            "[cyan]/llm on|off[/cyan]     Toggle local LLM synthesis\n"
            "[cyan]/history[/cyan]        Show recent saved searches\n"
            "[cyan]/dropped[/cyan]        Show pruned/errored URLs from the last crawl\n"
            "[cyan]/status[/cyan]         Show runtime health table\n"
            "[cyan]/help[/cyan]           Show this help\n"
            "[cyan]exit[/cyan] / [cyan]/stop[/cyan]    Quit and stop managed Ollama",
            title="[bold]DeepZero Commands[/bold]",
            border_style="dim",
        )
    )


def _render_history_table(console: Console, limit: int = 10) -> None:
    async def _run():
        async with SQLiteCache() as c:
            return await c.list_history(limit=limit)

    rows = asyncio.run(_run())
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
            escape(str(row["query"])[:60]),
            str(len(items)),
            str(stats.get("extraction_tokens", 0)),
        )
    console.print(table)


@app.command("chat")
def chat_cmd(
    mode: Annotated[SearchMode, typer.Option("--mode", help="Initial focus mode.")] = "web",
    model: Annotated[str, typer.Option("--model", help="Ollama model name.")] = "qwen3.5:4b",
    base_url: Annotated[str, typer.Option("--base-url", help="Ollama endpoint URL.")] = "http://localhost:11434",
    depth: Annotated[int, typer.Option("--depth", min=0, max=6)] = 2,
    max_pages: Annotated[int, typer.Option("--max-pages", min=1, max=50)] = 10,
    no_llm: Annotated[bool, typer.Option("--no-llm")] = False,
) -> None:
    """Interactive REPL keeping FastEmbed + Ollama warm in memory; exits cleanly."""
    _configure_stdio()
    console = Console()
    started_ollama = False
    llm_enabled = not no_llm
    active_mode: SearchMode = mode

    if llm_enabled:
        ok, started_ollama, msg = ensure_ollama_ready(
            base_url=base_url,
            model=model,
            auto_pull=True,
            on_status=lambda s: console.print(f"[dim]{escape(s)}[/dim]"),
        )
        if ok:
            console.print(f"[green]OK[/green] {escape(msg)}")
        else:
            llm_enabled = False
            console.print(f"[yellow]WARN[/yellow] {escape(msg)} Running in zero-LLM mode.")

    scorer = LocalScorer()
    console.print(
        Panel(
            "[bold cyan]DeepZero[/bold cyan] interactive terminal  "
            "[dim](zero-LLM navigation · grounded answers)[/dim]\n"
            "[dim]Type a question, or [cyan]/fast[/cyan], [cyan]/deep[/cyan], [cyan]/mode[/cyan], "
            "[cyan]/llm[/cyan], [cyan]/history[/cyan], [cyan]/help[/cyan], [cyan]exit[/cyan].[/dim]",
            border_style="cyan",
            padding=(0, 1),
        )
    )

    try:
        while True:
            prompt_tag = f"{active_mode}" if llm_enabled else f"{active_mode}·0tok"
            try:
                raw = console.input(f"[bold cyan]dz[{prompt_tag}]> [/bold cyan]").strip()
            except EOFError:
                break
            if not raw:
                continue

            lower = raw.lower()
            if lower in {"exit", "quit", "q", "/exit", "/quit", "/stop"}:
                break
            if lower == "/help":
                _print_chat_help(console)
                continue
            if lower == "/status":
                _render_status_table(console, base_url=base_url, model=model)
                continue
            if lower == "/history":
                _render_history_table(console, limit=10)
                continue
            if lower == "/dropped":
                _render_dropped(console, _LAST_DROPPED)
                continue
            if lower.startswith("/mode"):
                parts = raw.split(maxsplit=1)
                if len(parts) == 2 and parts[1].strip().lower() in _VALID_MODES:
                    active_mode = parts[1].strip().lower()  # type: ignore[assignment]
                    console.print(f"[green]Mode:[/green] {active_mode}")
                else:
                    console.print(f"[yellow]Usage:[/yellow] /mode {'|'.join(sorted(_VALID_MODES))}")
                continue
            if lower.startswith("/llm"):
                parts = raw.split(maxsplit=1)
                if len(parts) == 2 and parts[1].strip().lower() in {"on", "off"}:
                    want_on = parts[1].strip().lower() == "on"
                    if want_on and not llm_enabled:
                        ok, started_now, msg = ensure_ollama_ready(
                            base_url=base_url,
                            model=model,
                            auto_pull=True,
                            on_status=lambda s: console.print(f"[dim]{escape(s)}[/dim]"),
                        )
                        started_ollama = started_ollama or started_now
                        llm_enabled = ok
                        console.print(f"[{'green' if ok else 'yellow'}]{escape(msg)}[/{'green' if ok else 'yellow'}]")
                    else:
                        llm_enabled = want_on
                        console.print(f"[green]LLM:[/green] {'on' if llm_enabled else 'off (zero-LLM)'}")
                else:
                    console.print("[yellow]Usage:[/yellow] /llm on|off")
                continue

            run_query = raw
            run_depth = depth
            run_pages = max_pages
            run_per_domain = 4
            run_timeout: float | None = 45.0
            run_no_llm = not llm_enabled
            run_early_stop = True
            run_bypass_search = False
            run_max_seeds = 12
            run_explore = 0.0
            run_max_chars = 6_000
            run_threshold = 0.52
            run_top_k = 12
            run_http_timeout: tuple[float, float] = (3.5, 8.0)

            if lower.startswith("/fast "):
                run_query = raw[6:].strip()
                run_depth = 1
                run_pages = 6
                run_per_domain = 3
                run_timeout = 25.0
                run_no_llm = True
            elif lower.startswith("/deep "):
                run_query = raw[6:].strip()
                run_depth = 4
                run_pages = 20
                run_per_domain = 4
                run_top_k = 18
                run_threshold = 0.42
                run_timeout = 75.0
                run_early_stop = False
                run_bypass_search = True
                run_max_seeds = 20
                run_explore = 0.18
                run_max_chars = 9_500
                run_http_timeout = (6.0, 12.0)
            elif lower.startswith("/"):
                console.print(f"[yellow]Unknown command:[/yellow] {escape(raw.split()[0])}. Type [cyan]/help[/cyan].")
                continue

            if not run_query:
                continue

            config = CrawlConfig(
                query=run_query,
                mode=active_mode,
                max_depth=run_depth,
                max_pages=run_pages,
                max_pages_per_domain=run_per_domain,
                top_k_chunks=run_top_k,
                chunk_threshold=run_threshold,
                timeout_sec=run_timeout,
                llm_model=model,
                llm_base_url=base_url,
            )
            report, chunks = asyncio.run(
                _run_pipeline(
                    config=config,
                    seed_url=None,
                    no_llm=run_no_llm,
                    json_output=False,
                    use_cache=True,
                    scorer=scorer,
                    allow_early_stop=run_early_stop,
                    bypass_search_cache=run_bypass_search,
                    max_seeds=run_max_seeds,
                    explore_ratio=run_explore,
                    max_context_chars=run_max_chars,
                    http_timeout=run_http_timeout,
                )
            )
            _render_report(console, report, no_llm=run_no_llm, chunks=chunks, other_hits=_LAST_OTHER_HITS)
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
    if clear:
        async def _clear() -> None:
            async with SQLiteCache() as c:
                await c.clear_history()

        asyncio.run(_clear())
        console.print("[green]History cleared.[/green]")
        return
    _render_history_table(console, limit=limit)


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


def resolve_cli_argv(argv: list[str]) -> list[str]:
    """Normalize argv: zero-arg opens interactive REPL; bare query invokes search."""
    if not argv:
        return ["chat"]
    if argv[0] not in _SUBCOMMANDS and not argv[0].startswith("-"):
        return ["search", *argv]
    return list(argv)


def main() -> None:
    """Zero-arg `dz` launches interactive REPL; `dz "query"` runs search; subcommands work directly."""
    sys.argv[1:] = resolve_cli_argv(sys.argv[1:])
    app()


if __name__ == "__main__":
    main()
