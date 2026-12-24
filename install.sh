#!/usr/bin/env bash
set -euo pipefail

SKIP_CHROMIUM=0
if [[ "${1:-}" == "--skip-chromium" ]]; then
  SKIP_CHROMIUM=1
fi

echo "=== DeepZero Installer ==="
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1. Install uv if missing
if ! command -v uv >/dev/null 2>&1; then
  echo "[1/4] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
else
  echo "[1/4] uv already installed."
fi

# 2. Sync Python deps + optional Playwright Chromium
cd "$PROJECT_DIR"
echo "[2/4] Installing Python dependencies..."
uv sync
if [[ "$SKIP_CHROMIUM" -eq 1 ]]; then
  echo "[3/4] Skipping Playwright Chromium (--skip-chromium)."
else
  echo "[3/4] Installing Playwright Chromium (SPA JS fallback)..."
  uv run playwright install chromium
fi

# 3. Install global `dz` shim in ~/.local/bin
mkdir -p "$HOME/.local/bin"
cat > "$HOME/.local/bin/dz" <<EOF
#!/usr/bin/env bash
exec uv --directory "$PROJECT_DIR" run dz "\$@"
EOF
chmod +x "$HOME/.local/bin/dz"
echo "[4/4] Installed global 'dz' command -> $HOME/.local/bin/dz"

if ! command -v ollama >/dev/null 2>&1; then
  echo "Optional: install Ollama from https://ollama.com for local LLM synthesis."
  echo "Zero-LLM mode ('dz fast \"your query\"') works out of the box!"
fi

echo ""
echo "Done! Ensure ~/.local/bin is in PATH. Commands:"
echo "  dz                 # interactive REPL (keeps models warm)"
echo "  dz \"your question\" # search + grounded answer"
echo "  dz fast \"query\"    # instant zero-LLM retrieval (0 tokens)"
echo "  dz deep \"query\"    # thorough multi-hop search"
echo "  dz stop            # stop Ollama cleanly"
