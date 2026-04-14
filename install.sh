#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"

uv tool install --force --reinstall --from "$REPO_DIR" code-index

echo "Installed: $(which code-index)"
echo "Run 'code-index analyze .' in any repo to index it."
