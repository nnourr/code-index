"""Shared helpers for query modules."""

from __future__ import annotations

from code_index.config import EdgeType
from code_index.graph.models import Node
from code_index.storage.db import IndexDatabase


def node_to_dict(node: Node, include_content: bool = False) -> dict:
    """Convert a Node to a serialisable dict."""
    d: dict = {
        "node_id": node.id,
        "name": node.name,
        "label": node.label,
        "file_path": node.file_path,
        "start_line": node.start_line,
        "end_line": node.end_line,
        "language": node.language,
        "is_exported": node.is_exported,
        "signature": node.signature,
        "docstring": node.docstring,
    }
    if include_content:
        d["content"] = node.content
    return d


def resolve_node(
    db: IndexDatabase,
    name: str | None = None,
    uid: str | None = None,
    file_path: str | None = None,
) -> Node | None:
    """Resolve a node by ID, name, or name + file_path."""
    if uid:
        node = db.get_node_by_id(uid)
        if node is not None:
            return node

    if name:
        candidates = db.get_nodes_by_name(name)
        if not candidates and uid:
            candidates = db.get_nodes_by_name(uid)
        if not candidates:
            return None

        if file_path:
            for c in candidates:
                if c.file_path == file_path:
                    return c

        return candidates[0]

    return None


def collect_process_participation(
    db: IndexDatabase, node_id: str
) -> list[dict]:
    """Find all processes a symbol participates in (both directions)."""
    processes: list[dict] = []
    seen: set[str] = set()

    for edge in db.get_edges_to(node_id, edge_type=EdgeType.STEP_IN_PROCESS):
        proc = db.get_node_by_id(edge.source_id)
        if proc is not None and proc.id not in seen:
            seen.add(proc.id)
            processes.append({
                "process_id": proc.id,
                "process_name": proc.name,
                "process_type": proc.process_type,
                "step": edge.step,
            })

    for edge in db.get_edges_from(node_id, edge_type=EdgeType.STEP_IN_PROCESS):
        proc = db.get_node_by_id(edge.target_id)
        if proc is not None and proc.id not in seen:
            seen.add(proc.id)
            processes.append({
                "process_id": proc.id,
                "process_name": proc.name,
                "process_type": proc.process_type,
                "step": edge.step,
            })

    return processes


def collect_affected_processes(
    db: IndexDatabase, node_ids: set[str]
) -> list[dict]:
    """Find all processes affected by a set of symbol node IDs."""
    processes: list[dict] = []
    seen: set[str] = set()

    for node_id in node_ids:
        for edge in db.get_edges_to(node_id, edge_type=EdgeType.STEP_IN_PROCESS):
            proc = db.get_node_by_id(edge.source_id)
            if proc and proc.id not in seen:
                seen.add(proc.id)
                processes.append({
                    "process_id": proc.id,
                    "process_name": proc.name,
                    "process_type": proc.process_type,
                })
        for edge in db.get_edges_from(node_id, edge_type=EdgeType.STEP_IN_PROCESS):
            proc = db.get_node_by_id(edge.target_id)
            if proc and proc.id not in seen:
                seen.add(proc.id)
                processes.append({
                    "process_id": proc.id,
                    "process_name": proc.name,
                    "process_type": proc.process_type,
                })

    return processes
