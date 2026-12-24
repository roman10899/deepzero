"""Phase 5 tests: CLI TUI helpers, JSON/--no-llm flow, and MCP server tool registration."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

from typer.testing import CliRunner

from deepzero.cli import app
from deepzero.mcp_server import format_report_markdown, mcp
from deepzero.models import CrawlStats, ExtractedItem, FinalReport

runner = CliRunner()


def test_cli_no_llm_json_against_local_server() -> None:
    html = (
        "<html><head><title>DeepZero CLI Test</title></head><body>"
        "<article><h1>DeepZero Zero Token Navigation</h1>"
        "<p>DeepZero navigates web pages using FastEmbed ONNX embeddings and BM25 "
        "scoring on CPU so navigation consumes strictly zero LLM tokens.</p>"
        "</article></body></html>"
    )

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            encoded = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        result = runner.invoke(
            app,
            [
                "search",
                "DeepZero zero LLM tokens navigation",
                "--seed-url",
                f"http://127.0.0.1:{port}/",
                "--max-pages",
                "1",
                "--no-llm",
                "--no-cache",
                "--no-playwright",
                "--json",
            ],
        )
        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        report = FinalReport.model_validate(payload)
        assert report.stats.nav_tokens == 0
        assert report.stats.extraction_tokens == 0
        assert report.stats.pages_visited == 1
        assert len(report.items) >= 1
    finally:
        server.shutdown()
        server.server_close()


async def test_mcp_server_lists_deep_search_tool() -> None:
    tools = await mcp.list_tools()
    names = [t.name for t in tools]
    assert "deep_search" in names


def test_format_report_markdown() -> None:
    report = FinalReport(
        query="test query",
        summary="Concise grounded answer.",
        items=[
            ExtractedItem(
                claim="Zero LLM nav tokens.",
                evidence_quote="consumes strictly zero LLM tokens",
                source_url="https://example.com/docs",
                verified=True,
            )
        ],
        stats=CrawlStats(pages_visited=3, links_pruned=5, nav_tokens=0, extraction_tokens=120, elapsed_sec=1.5),
    )
    md = format_report_markdown(report)
    assert "## Summary" in md
    assert "https://example.com/docs" in md
    assert "Nav tokens: 0" in md
    assert "Extract tokens: 120" in md


async def test_mcp_deep_search_falls_back_when_llm_fails() -> None:
    from unittest.mock import AsyncMock, patch
    from deepzero.crawler import CrawlOutput
    from deepzero.mcp_server import deep_search
    from deepzero.models import ScoredChunk

    fake_out = CrawlOutput(
        chunks=[
            ScoredChunk(
                url="https://example.com/doc",
                text="DeepZero falls back cleanly when the local LLM is unreachable.",
                score=0.81,
                depth=0,
            )
        ],
        stats=CrawlStats(pages_visited=1, nav_tokens=0, elapsed_sec=0.2),
        visited_urls=["https://example.com/doc"],
        events=[],
    )

    with (
        patch("deepzero.mcp_server.DeepZeroCrawler.run", new=AsyncMock(return_value=fake_out)),
        patch(
            "deepzero.mcp_server.extract_grounded_answer",
            new=AsyncMock(side_effect=ConnectionError("ollama offline")),
        ),
    ):
        md = await deep_search(query="fallback test", seed_url="https://example.com/doc", max_pages=1)

    assert "LLM extraction unavailable" in md
    assert "https://example.com/doc" in md
    assert "Nav tokens: 0" in md
