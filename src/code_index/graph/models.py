"""Core graph data-models: Node, Edge, KnowledgeGraph."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterator


def make_node_id(file_path: str, name: str, label: str, start_line: int) -> str:
    """Deterministic node ID: SHA-256 of ``file_path:name:label:start_line``."""
    raw = f"{file_path}:{name}:{label}:{start_line}"
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass
class Node:
    """A single vertex in the knowledge graph.

    Core fields live as top-level attributes.  Label-specific metadata
    (community cohesion, process steps, etc.) goes into ``properties``.
    """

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

    # Generic property bag for label-specific metadata.
    # Community nodes: cohesion, symbol_count, keywords, description
    # Process nodes: process_type, step_count, entry_point_id, terminal_id
    properties: dict[str, Any] = field(default_factory=dict)

    # ── Convenience accessors for common properties ────────────────
    @property
    def cohesion(self) -> float | None:
        return self.properties.get("cohesion")

    @cohesion.setter
    def cohesion(self, value: float | None) -> None:
        if value is not None:
            self.properties["cohesion"] = value

    @property
    def symbol_count(self) -> int | None:
        return self.properties.get("symbol_count")

    @symbol_count.setter
    def symbol_count(self, value: int | None) -> None:
        if value is not None:
            self.properties["symbol_count"] = value

    @property
    def keywords(self) -> list[str] | None:
        return self.properties.get("keywords")

    @keywords.setter
    def keywords(self, value: list[str] | None) -> None:
        if value is not None:
            self.properties["keywords"] = value

    @property
    def process_type(self) -> str | None:
        return self.properties.get("process_type")

    @process_type.setter
    def process_type(self, value: str | None) -> None:
        if value is not None:
            self.properties["process_type"] = value

    @property
    def step_count(self) -> int | None:
        return self.properties.get("step_count")

    @step_count.setter
    def step_count(self, value: int | None) -> None:
        if value is not None:
            self.properties["step_count"] = value

    @property
    def entry_point_id(self) -> str | None:
        return self.properties.get("entry_point_id")

    @entry_point_id.setter
    def entry_point_id(self, value: str | None) -> None:
        if value is not None:
            self.properties["entry_point_id"] = value

    @property
    def terminal_id(self) -> str | None:
        return self.properties.get("terminal_id")

    @terminal_id.setter
    def terminal_id(self, value: str | None) -> None:
        if value is not None:
            self.properties["terminal_id"] = value

    @property
    def description(self) -> str | None:
        return self.properties.get("description")

    @description.setter
    def description(self, value: str | None) -> None:
        if value is not None:
            self.properties["description"] = value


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
