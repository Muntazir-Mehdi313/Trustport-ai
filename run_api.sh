#!/bin/sh
# Start the TRUSTPORT API on http://127.0.0.1:8000 (docs at /docs). Run from anywhere.
cd "$(dirname "$0")"
# macOS without Homebrew libomp: reuse scikit-learn's bundled OpenMP. Set here (not by the caller)
# because macOS strips DYLD_* variables when they pass through system programs like sh or nohup.
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/sklearn/.dylibs${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
exec .venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port "${PORT:-8000}"
