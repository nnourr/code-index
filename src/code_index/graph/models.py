"""Core graph data-models: Node, Edge, KnowledgeGraph."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterator


def make_node_id(file_path: str, name: str, label: str, start_line: int) -> str:
    """Deterministic node ID: SHA-256 of ``file_path:name:label:start_line``."""
    raw = f"{file_path}:{name}:{label}:{start_line}"
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass
class Node:
    """A single vertex in the knowledge graph."""

    id: str  # sha256(file_path + name + label + start_line)
    name: str
    label: str  # File, Folder, Function, Class, Method, Interface, …

    file_path: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    language: str | None = None
    is_exported: bool = False
    signature: str | None = None
    docstring: str | None = None
    content: str | None = None
    cohesion: float | None = None
    symbol_count: int | None = None
    keywords: list[str] | None = None
    description: str | None = None
    process_type: str | None = None
    step_count: int | None = None
    entry_point_id: str | None = None
    terminal_id: str | None = None


@dataclass
class Edge:
    """A directed relationship between two nodes."""

    source_id: str
    target_id: str
    type: str
    confidence: float = 1.0
    reason: str | None = None
    step: int | None = None


class KnowledgeGraph:
    """In-memory graph with O(1) node lookup and efficient edge iteration."""

    def __init__(self) -> None:
        self._nodes: dict[str, Node] = {}
        self._edges: list[Edge] = []
        self._edges_by_source: dict[str, list[Edge]] = defaultdict(list)
        self._edges_by_target: dict[str, list[Edge]] = defaultdict(list)
        self._edges_by_type: dict[str, list[Edge]] = defaultdict(list)

    # ── Mutators ────────────────────────────────────────────────────

    def add_node(self, node: Node) -> None:
        """Insert or replace a node."""
        self._nodes[node.id] = node

    def add_edge(self, edge: Edge) -> None:
        """Append an edge and update all indexes."""
        self._edges.append(edge)
        self._edges_by_source[edge.source_id].append(edge)
        self._edges_by_target[edge.target_id].append(edge)
        self._edges_by_type[edge.type].append(edge)

    def remove_nodes_by_file(self, file_path: str) -> int:
        """Remove every node whose ``file_path`` matches, plus associated edges.

        Returns the number of nodes removed.
        """
        ids_to_remove: set[str] = {
            nid for nid, n in self._nodes.items() if n.file_path == file_path
        }
        if not ids_to_remove:
            return 0

        for nid in ids_to_remove:
            del self._nodes[nid]

        # Rebuild edge lists, dropping any edge that touches a removed node.
        surviving: list[Edge] = [
            e
            for e in self._edges
            if e.source_id not in ids_to_remove and e.target_id not in ids_to_remove
        ]
        self._edges = surviving
        self._edges_by_source = defaultdict(list)
        self._edges_by_target = defaultdict(list)
        self._edges_by_type = defaultdict(list)
        for e in surviving:
            self._edges_by_source[e.source_id].append(e)
            self._edges_by_target[e.target_id].append(e)
            self._edges_by_type[e.type].append(e)

        return len(ids_to_remove)

    # ── Queries ─────────────────────────────────────────────────────

    def get_node(self, node_id: str) -> Node | None:
        return self._nodes.get(node_id)

    def get_edges_from(self, node_id: str) -> list[Edge]:
        return self._edges_by_source.get(node_id, [])

    def get_edges_to(self, node_id: str) -> list[Edge]:
        return self._edges_by_target.get(node_id, [])

    def get_edges_by_type(self, edge_type: str) -> list[Edge]:
        return self._edges_by_type.get(edge_type, [])

    # ── Iteration ───────────────────────────────────────────────────

    def iter_nodes(self) -> Iterator[Node]:
        return iter(self._nodes.values())

    def iter_edges(self) -> Iterator[Edge]:
        return iter(self._edges)

    # ── Properties ──────────────────────────────────────────────────

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        return len(self._edges)
