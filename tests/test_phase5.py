"""Phase 5 tests: CLI TUI helpers and JSON/--no-llm flow."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

from typer.testing import CliRunner

from deepzero.cli import app
from deepzero.models import FinalReport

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
