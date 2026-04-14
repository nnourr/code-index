#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"

uv tool install --force --reinstall --from "$REPO_DIR" code-index

# If a virtualenv is active, its bin/ may contain a stale `code-index` script
# from a previous pip/editable install.  That stale script shadows the uv-tool
# version and fails with "No module named 'code_index'".  Remove it so the
# uv-tool copy (in ~/.local/bin) wins.
if [ -n "${VIRTUAL_ENV:-}" ]; then
    VENV_BIN="$VIRTUAL_ENV/bin/code-index"
    if [ -f "$VENV_BIN" ]; then
        echo "Removing stale venv entry: $VENV_BIN"
        rm -f "$VENV_BIN"
        hash -r 2>/dev/null || true  # refresh shell's command cache
    fi
fi

echo "Installed: $(which code-index)"
echo "Run 'code-index setup' in any repo to get started."
