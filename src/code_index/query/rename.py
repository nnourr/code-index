"""Rename analysis: find all references to a symbol across the codebase."""

from __future__ import annotations

import subprocess

from code_index.config import CONFIDENCE_TEXT_MATCH, EdgeType
from code_index.query.helpers import node_to_dict, resolve_node
from code_index.storage.db import IndexDatabase


def plan_rename(
    db: IndexDatabase,
    symbol_name: str,
    new_name: str,
    file_path: str | None = None,
    dry_run: bool = True,
) -> dict:
    """Analyse graph references and text occurrences for a rename.

    Uses CALLS and IMPORTS edges from the graph, plus a text grep of the
    repo for additional occurrences. Returns an edit list with confidence.
    """
    node = resolve_node(db, name=symbol_name, file_path=file_path)
    if node is None:
        return {"symbol": symbol_name, "edits": [], "error": "Symbol not found"}

    edits: list[dict] = []
    seen_locations: set[str] = set()

    # The definition itself.
    if node.file_path and node.start_line:
        edits.append({
            "file_path": node.file_path,
            "line": node.start_line,
            "old_text": symbol_name,
            "new_text": new_name,
            "kind": "definition",
            "confidence": 1.0,
        })
        seen_locations.add(f"{node.file_path}:{node.start_line}")

    # References via CALLS edges (incoming).
    _collect_edge_refs(db, node.id, EdgeType.CALLS, "call_site", symbol_name,
                       new_name, edits, seen_locations, incoming=True)

    # References via IMPORTS edges (incoming).
    _collect_edge_refs(db, node.id, EdgeType.IMPORTS, "import", symbol_name,
                       new_name, edits, seen_locations, incoming=True)

    # Outgoing IMPORTS from this node.
    _collect_edge_refs(db, node.id, EdgeType.IMPORTS, "import_target", symbol_name,
                       new_name, edits, seen_locations, incoming=False)

    # Text grep for additional occurrences not captured by the graph.
    repo_root = db.get_meta("repo_root")
    if repo_root:
        _grep_text_matches(repo_root, symbol_name, new_name, edits, seen_locations)

    return {
        "symbol": node_to_dict(node),
        "new_name": new_name,
        "dry_run": dry_run,
        "edit_count": len(edits),
        "edits": edits,
    }


def _collect_edge_refs(
    db: IndexDatabase,
    node_id: str,
    edge_type: str,
    kind: str,
    old_text: str,
    new_text: str,
    edits: list[dict],
    seen: set[str],
    incoming: bool,
) -> None:
    """Collect edit entries from graph edges in a given direction."""
    edges = db.get_edges_to(node_id, edge_type=edge_type) if incoming else \
            db.get_edges_from(node_id, edge_type=edge_type)

    for edge in edges:
        ref_id = edge.source_id if incoming else edge.target_id
        ref_node = db.get_node_by_id(ref_id)
        if ref_node and ref_node.file_path and ref_node.start_line:
            key = f"{ref_node.file_path}:{ref_node.start_line}"
            if key not in seen:
                seen.add(key)
                edits.append({
                    "file_path": ref_node.file_path,
                    "line": ref_node.start_line,
                    "old_text": old_text,
                    "new_text": new_text,
                    "kind": kind,
                    "confidence": edge.confidence,
                })


def _grep_text_matches(
    repo_root: str,
    symbol_name: str,
    new_name: str,
    edits: list[dict],
    seen: set[str],
) -> None:
    """Grep the repo for text occurrences not found via graph edges."""
    try:
        result = subprocess.run(
            [
                "grep", "-rn",
                "--include=*.py", "--include=*.ts", "--include=*.tsx",
                "--include=*.js", "--include=*.jsx",
                symbol_name, repo_root,
            ],
            capture_output=True, text=True, timeout=15,
        )
        for grep_line in result.stdout.splitlines():
            parts = grep_line.split(":", 2)
            if len(parts) >= 2:
                gfile = parts[0]
                try:
                    gline = int(parts[1])
                except ValueError:
                    continue
                key = f"{gfile}:{gline}"
                if key not in seen:
                    seen.add(key)
                    edits.append({
                        "file_path": gfile,
                        "line": gline,
                        "old_text": symbol_name,
                        "new_text": new_name,
                        "kind": "text_match",
                        "confidence": CONFIDENCE_TEXT_MATCH,
                    })
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
