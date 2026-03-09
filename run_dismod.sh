#!/usr/bin/env bash
set -euo pipefail

# One-command launcher for DisMod-Lite.
# Default mode starts Streamlit UI.
# Optional mode: --cli runs examples/example_run.py

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$SCRIPT_DIR/dismod_lite"
VENV_DIR="$APP_DIR/.venv"
PYTHON_BIN=""

if [[ ! -d "$APP_DIR" ]]; then
  echo "Error: dismod_lite directory not found at: $APP_DIR" >&2
  exit 1
fi

MODE="web"
if [[ "${1:-}" == "--cli" ]]; then
  MODE="cli"
elif [[ "${1:-}" == "--web" || -z "${1:-}" ]]; then
  MODE="web"
elif [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<USAGE
Usage: ./run_dismod.sh [--web|--cli]

  --web   Start Streamlit UI (default)
  --cli   Run examples/example_run.py
USAGE
  exit 0
else
  echo "Unknown option: $1" >&2
  echo "Run ./run_dismod.sh --help" >&2
  exit 1
fi

if [[ ! -d "$VENV_DIR" ]]; then
  echo "Creating virtual environment at $VENV_DIR"
  if command -v python3 >/dev/null 2>&1; then
    python3 -m venv "$VENV_DIR"
  else
    echo "Error: python3 is not installed or not in PATH." >&2
    exit 1
  fi
fi

if [[ -x "$VENV_DIR/bin/python" ]]; then
  PYTHON_BIN="$VENV_DIR/bin/python"
else
  echo "Error: virtual environment Python not found at $VENV_DIR/bin/python" >&2
  exit 1
fi

# Ensure dependencies are installed/updated for this environment.
echo "Installing dependencies from requirements.txt"
"$PYTHON_BIN" -m pip install -r "$APP_DIR/requirements.txt"

cd "$APP_DIR"

if [[ "$MODE" == "cli" ]]; then
  echo "Running CLI example..."
  exec "$PYTHON_BIN" examples/example_run.py
else
  echo "Starting Streamlit app at http://localhost:8501"
  exec "$PYTHON_BIN" -m streamlit run ui/app.py
fi
