"""Detect affected symbols and processes from a git diff."""

from __future__ import annotations

import logging
import subprocess

from code_index.query.helpers import collect_affected_processes
from code_index.storage.db import IndexDatabase

logger = logging.getLogger(__name__)


def detect_changes(
    db: IndexDatabase,
    scope: str = "HEAD~1..HEAD",
    base_ref: str | None = None,
    repo_path: str | None = None,
) -> dict:
    """Map a git diff to affected symbols and processes in the knowledge graph."""
    diff_range = base_ref if base_ref else scope
    cmd = ["git", "diff", "--unified=0", "--no-color", diff_range]
    cwd = repo_path or "."

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, cwd=cwd, timeout=30,
        )
        diff_output = result.stdout
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        logger.warning("git diff failed: %s", exc)
        return {
            "error": str(exc),
            "hunks": [],
            "affected_symbols": [],
            "affected_processes": [],
        }

    hunks = _parse_hunks(diff_output)

    # Find overlapping nodes for each hunk.
    affected_symbols: list[dict] = []
    seen_node_ids: set[str] = set()
    affected_files: set[str] = set()

    for hunk in hunks:
        affected_files.add(hunk["file_path"])
        nodes_in_file = db.get_nodes_by_file(hunk["file_path"])
        for node in nodes_in_file:
            if node.id in seen_node_ids:
                continue
            if node.start_line is None or node.end_line is None:
                continue
            if node.start_line <= hunk["end_line"] and node.end_line >= hunk["start_line"]:
                seen_node_ids.add(node.id)
                affected_symbols.append({
                    "node_id": node.id,
                    "name": node.name,
                    "label": node.label,
                    "file_path": node.file_path,
                    "start_line": node.start_line,
                    "end_line": node.end_line,
                })

    affected_processes = collect_affected_processes(db, seen_node_ids)

    return {
        "scope": diff_range,
        "affected_files": sorted(affected_files),
        "hunks": hunks,
        "affected_symbols": affected_symbols,
        "affected_processes": affected_processes,
    }


def _parse_hunks(diff_output: str) -> list[dict]:
    """Extract file paths and changed line ranges from unified diff output."""
    hunks: list[dict] = []
    current_file: str | None = None

    for line in diff_output.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:]
        elif line.startswith("@@ ") and current_file:
            parts = line.split()
            if len(parts) >= 3:
                new_range = parts[2]
                if new_range.startswith("+"):
                    new_range = new_range[1:]
                if "," in new_range:
                    start_str, count_str = new_range.split(",", 1)
                    start = int(start_str)
                    count = int(count_str)
                else:
                    start = int(new_range)
                    count = 1
                end = start + max(count - 1, 0)
                hunks.append({
                    "file_path": current_file,
                    "start_line": start,
                    "end_line": end,
                })

    return hunks
