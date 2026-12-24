"""Unit tests for v0.5 terminal-first CLI UX (zero-arg REPL routing, presets, graceful Ollama fallback)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from typer.testing import CliRunner

from deepzero.cli import app, resolve_cli_argv
from deepzero.models import FinalReport

runner = CliRunner()


def test_resolve_cli_argv_routes_zero_arg_to_chat_and_bare_query_to_search() -> None:
    assert resolve_cli_argv([]) == ["chat"]
    assert resolve_cli_argv(["python asyncio"]) == ["search", "python asyncio"]
    assert resolve_cli_argv(["fast", "python asyncio"]) == ["fast", "python asyncio"]
    assert resolve_cli_argv(["deep", "python asyncio"]) == ["deep", "python asyncio"]
    assert resolve_cli_argv(["stop"]) == ["stop"]
    assert resolve_cli_argv(["--help"]) == ["--help"]
    assert "up" not in {cmd.name for cmd in app.registered_commands}


def test_fast_preset_runs_zero_llm_json() -> None:
    html = (
        "<html><head><title>Fast Preset Test</title></head><body>"
        "<article><h1>DeepZero Fast</h1>"
        "<p>DeepZero fast preset retrieves top ranked chunks with zero LLM tokens.</p>"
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
        res = runner.invoke(
            app,
            ["fast", "DeepZero fast preset", "--seed-url", f"http://127.0.0.1:{port}/", "--json"],
        )
        assert res.exit_code == 0, res.output
        report = FinalReport.model_validate(json.loads(res.stdout))
        assert report.stats.nav_tokens == 0
        assert report.stats.extraction_tokens == 0
        assert report.stats.pages_visited == 1
    finally:
        server.shutdown()
        server.server_close()


def test_search_falls_back_to_zero_llm_when_ollama_unavailable() -> None:
    html = (
        "<html><head><title>Fallback Test</title></head><body>"
        "<article><h1>Offline Ollama</h1>"
        "<p>When Ollama is not installed DeepZero falls back cleanly to zero-LLM ranked chunks.</p>"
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
        with patch("deepzero.cli.ensure_ollama_ready", return_value=(False, False, "Ollama not installed")):
            res = runner.invoke(
                app,
                ["search", "DeepZero fallback offline Ollama", "--seed-url", f"http://127.0.0.1:{port}/", "--json"],
            )
        assert res.exit_code == 0, res.output
        report = FinalReport.model_validate(json.loads(res.stdout))
        assert report.stats.nav_tokens == 0
        assert report.stats.extraction_tokens == 0
        assert "Zero-LLM mode" in report.summary
    finally:
        server.shutdown()
        server.server_close()


def test_chat_repl_handles_slash_commands_and_exits_cleanly() -> None:
    res = runner.invoke(
        app,
        ["chat", "--no-llm"],
        input="/help\n/mode docs\n/llm off\nexit\n",
    )
    assert res.exit_code == 0, res.output
    assert "/fast" in res.output
    assert "Mode: docs" in res.output
    assert "LLM: off" in res.output
    assert "Bye." in res.output


def test_status_and_doctor_omit_web_ui() -> None:
    fake_status = {
        "ollama_binary": "",
        "ollama_up": False,
        "ollama_models": [],
        "target_model_ready": False,
        "managed_ollama_pid": None,
        "playwright_chromium": True,
        "fastembed_cached": True,
        "cache_path": "cache.db",
        "cache_size_mb": 0.5,
    }
    with patch("deepzero.cli.get_system_status", return_value=fake_status):
        r_status = runner.invoke(app, ["status"])
        assert r_status.exit_code == 0, r_status.output
        assert "Web UI" not in r_status.output
        assert "Ollama Server" in r_status.output

        r_doc = runner.invoke(app, ["doctor"])
        assert r_doc.exit_code == 0, r_doc.output
        assert "dz fast" in r_doc.output
