"""One-command lifecycle management for Ollama, local Web UI, and DeepZero health checks."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from deepzero.cache import DEFAULT_CACHE_PATH

STATE_DIR = Path.home() / ".cache" / "deepzero"
STATE_FILE = STATE_DIR / "runtime.json"


def _normalize_ollama_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    if (parsed.hostname or "").lower() == "localhost":
        netloc = parsed.netloc.replace("localhost", "127.0.0.1", 1)
        return parsed._replace(netloc=netloc).geturl().rstrip("/")
    return base_url.rstrip("/")


def load_state() -> dict[str, Any]:
    """Read managed runtime PID state from disk."""
    if not STATE_FILE.exists():
        return {}
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_state(state: dict[str, Any]) -> None:
    """Persist managed runtime PID state."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def clear_state_keys(*keys: str) -> None:
    """Remove specified keys from runtime state file."""
    state = load_state()
    for key in keys:
        state.pop(key, None)
    if state:
        save_state(state)
    elif STATE_FILE.exists():
        try:
            STATE_FILE.unlink()
        except OSError:
            pass


def find_ollama_binary() -> Path | None:
    """Locate the ollama executable on PATH or standard install locations."""
    found = shutil.which("ollama")
    if found:
        return Path(found)
    candidates: list[Path] = []
    local_app = os.getenv("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "Programs" / "Ollama" / "ollama.exe")
    candidates.extend(
        [
            Path(r"C:\Program Files\Ollama\ollama.exe"),
            Path("/usr/local/bin/ollama"),
            Path("/opt/homebrew/bin/ollama"),
        ]
    )
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def is_pid_alive(pid: int | None) -> bool:
    """Check whether a process ID is currently running."""
    if not pid or pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            return str(pid) in out and "No tasks" not in out
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def terminate_pid(pid: int | None) -> bool:
    """Cleanly terminate a process tree by PID."""
    if not pid or pid <= 0:
        return False
    if not is_pid_alive(pid):
        return False
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            os.kill(pid, signal.SIGTERM)
        return True
    except Exception:
        return False


def list_ollama_models(base_url: str = "http://localhost:11434", timeout: float = 2.0) -> list[str] | None:
    """Return list of installed model names, or None if Ollama server is unreachable."""
    url = f"{_normalize_ollama_url(base_url)}/api/tags"
    try:
        resp = httpx.get(url, timeout=timeout)
        if resp.status_code != 200:
            return None
        payload = resp.json()
        return [
            str(m.get("name"))
            for m in payload.get("models", [])
            if isinstance(m, dict) and m.get("name")
        ]
    except Exception:
        return None


def is_ollama_up(base_url: str = "http://localhost:11434") -> bool:
    return list_ollama_models(base_url, timeout=1.5) is not None


def _model_matches(target: str, installed: list[str]) -> bool:
    tgt = target.strip().lower()
    for name in installed:
        n = name.strip().lower()
        if n == tgt or (":" not in tgt and n == f"{tgt}:latest"):
            return True
    return False


def start_ollama_daemon(
    base_url: str = "http://localhost:11434",
    wait_seconds: float = 20.0,
) -> tuple[bool, int | None, str]:
    """Start `ollama serve` in the background and wait until its HTTP API responds."""
    binary = find_ollama_binary()
    if binary is None:
        return False, None, "Ollama binary not found. Install Ollama first."

    creationflags = 0
    if sys.platform == "win32":
        creationflags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )

    proc = subprocess.Popen(
        [str(binary), "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        creationflags=creationflags,
        start_new_session=(sys.platform != "win32"),
    )

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if is_ollama_up(base_url):
            state = load_state()
            state["ollama_pid"] = proc.pid
            save_state(state)
            return True, proc.pid, f"Ollama started (PID {proc.pid})."
        if proc.poll() is not None:
            return False, None, f"Ollama exited immediately with code {proc.returncode}."
        time.sleep(0.4)

    terminate_pid(proc.pid)
    return False, None, "Ollama did not become ready within timeout."


def pull_ollama_model(model: str) -> tuple[bool, str]:
    """Pull a model using the ollama CLI binary."""
    binary = find_ollama_binary()
    if binary is None:
        return False, "Ollama binary not found."
    res = subprocess.run([str(binary), "pull", model], check=False)
    if res.returncode == 0:
        return True, f"Model '{model}' ready."
    return False, f"Failed to pull '{model}' (exit code {res.returncode})."


def ensure_ollama_ready(
    base_url: str = "http://localhost:11434",
    model: str = "qwen3.5:4b",
    auto_pull: bool = True,
    on_status: Callable[[str], None] | None = None,
) -> tuple[bool, bool, str]:
    """Ensure Ollama is running and model is available.

    Returns (ok, started_by_us, message).
    """
    notify = on_status or (lambda _msg: None)
    started_here = False
    models = list_ollama_models(base_url, timeout=1.5)

    if models is None:
        notify("Starting Ollama server...")
        ok, _pid, msg = start_ollama_daemon(base_url=base_url)
        if not ok:
            return False, False, msg
        started_here = True
        models = list_ollama_models(base_url, timeout=3.0) or []

    if not _model_matches(model, models):
        if not auto_pull:
            return False, started_here, f"Model '{model}' is not pulled."
        notify(f"Pulling Ollama model '{model}'...")
        ok, msg = pull_ollama_model(model)
        if not ok:
            return False, started_here, msg

    return True, started_here, f"Ollama ready with '{model}'."


def stop_ollama_processes(force_all: bool = False) -> list[str]:
    """Stop managed Ollama PID (and optionally all ollama processes)."""
    actions: list[str] = []
    state = load_state()
    ollama_pid = state.get("ollama_pid")
    if isinstance(ollama_pid, int) and terminate_pid(ollama_pid):
        actions.append(f"Stopped managed Ollama (PID {ollama_pid}).")
    clear_state_keys("ollama_pid")

    if force_all:
        if sys.platform == "win32":
            res = subprocess.run(
                ["taskkill", "/IM", "ollama.exe", "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if res.returncode == 0:
                actions.append("Stopped all ollama.exe processes.")
        else:
            res = subprocess.run(["pkill", "-f", "ollama serve"], check=False)
            if res.returncode == 0:
                actions.append("Stopped ollama serve processes.")
    return actions


def stop_all(force_ollama: bool = False) -> list[str]:
    """Shut down managed DeepZero Web UI and Ollama daemon cleanly."""
    actions: list[str] = []
    state = load_state()
    web_pid = state.get("web_pid")
    if isinstance(web_pid, int) and terminate_pid(web_pid):
        actions.append(f"Stopped DeepZero Web UI (PID {web_pid}).")
    clear_state_keys("web_pid", "web_port")
    actions.extend(stop_ollama_processes(force_all=force_ollama))
    return actions


def is_playwright_chromium_ready() -> bool:
    """Detect whether Playwright's Chromium binary is installed on disk."""
    candidates: list[Path] = []
    env_path = os.getenv("PLAYWRIGHT_BROWSERS_PATH")
    if env_path:
        candidates.append(Path(env_path))
    local_app = os.getenv("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "ms-playwright")
    candidates.append(Path.home() / ".cache" / "ms-playwright")
    for root in candidates:
        if root.exists() and any(p.name.startswith("chromium") for p in root.iterdir()):
            return True
    return False


def is_fastembed_cached() -> bool:
    """Check whether a FastEmbed multilingual model cache exists."""
    roots: list[Path] = []
    env_cache = os.getenv("FASTEMBED_CACHE_PATH")
    if env_cache:
        roots.append(Path(env_cache))
    roots.append(Path(tempfile.gettempdir()) / "fastembed_cache")
    for root in roots:
        if root.exists() and any(
            any(tok in p.name for tok in ("potion", "MiniLM", "e5")) for p in root.iterdir()
        ):
            return True
    return False


def is_port_free(port: int, host: str = "127.0.0.1") -> bool:
    """Return True if TCP port is available on host."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) != 0


def get_system_status(
    base_url: str = "http://localhost:11434",
    model: str = "qwen3.5:4b",
) -> dict[str, Any]:
    """Return a concise health snapshot of DeepZero's local runtime."""
    models = list_ollama_models(base_url, timeout=1.5)
    state = load_state()
    cache_size_mb = (
        round(DEFAULT_CACHE_PATH.stat().st_size / (1024 * 1024), 2)
        if DEFAULT_CACHE_PATH.exists()
        else 0.0
    )
    web_pid = state.get("web_pid")
    ollama_pid = state.get("ollama_pid")
    return {
        "ollama_binary": str(find_ollama_binary() or ""),
        "ollama_up": models is not None,
        "ollama_models": models or [],
        "target_model_ready": bool(models is not None and _model_matches(model, models)),
        "managed_ollama_pid": ollama_pid if is_pid_alive(ollama_pid) else None,
        "web_pid": web_pid if is_pid_alive(web_pid) else None,
        "web_port": state.get("web_port") if is_pid_alive(web_pid) else None,
        "playwright_chromium": is_playwright_chromium_ready(),
        "fastembed_cached": is_fastembed_cached(),
        "cache_path": str(DEFAULT_CACHE_PATH),
        "cache_size_mb": cache_size_mb,
    }
