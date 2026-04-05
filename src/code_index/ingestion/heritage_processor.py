"""Extract inheritance relationships from parsed source and build graph edges."""

from __future__ import annotations

from code_index.config import EdgeType, NodeLabel
from code_index.graph.models import Edge, KnowledgeGraph, Node
from code_index.ingestion.import_resolver import SymbolTable
from code_index.ingestion.parser_base import ParseResult, ParsedSymbol


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _find_node(graph: KnowledgeGraph, name: str, file_path: str) -> Node | None:
    """Return the first node whose *name* and *file_path* both match."""
    for node in graph.iter_nodes():
        if node.name == name and node.file_path == file_path:
            return node
    return None


def _get_class_methods(graph: KnowledgeGraph, class_node_id: str) -> list[str]:
    """Return a list of method node IDs linked to *class_node_id* via HAS_METHOD edges."""
    return [
        edge.target_id
        for edge in graph.get_edges_from(class_node_id)
        if edge.type == EdgeType.HAS_METHOD
    ]


def _collect_symbols(symbols: list[ParsedSymbol]) -> list[ParsedSymbol]:
    """Flatten *symbols* into a single list including all nested children."""
    result: list[ParsedSymbol] = []
    for sym in symbols:
        result.append(sym)
        if sym.children:
            result.extend(_collect_symbols(sym.children))
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def process_heritage(
    graph: KnowledgeGraph,
    parse_results: dict[str, ParseResult],
    symbol_table: SymbolTable,
) -> list[Edge]:
    """Returns EXTENDS, IMPLEMENTS, HAS_METHOD, OVERRIDES edges.

    Phase 1 - Inheritance: For each ParsedHeritage in each file:
      - Find child node in graph by name+file
      - Resolve parent via symbol_table.resolve()
      - If kind=="implements" or parent is Interface -> IMPLEMENTS edge
      - Else -> EXTENDS edge, confidence 1.0

    Phase 2 - HAS_METHOD: For each file's symbols with parent_name:
      - Find parent class node and method node
      - Create HAS_METHOD edge (class -> method)

    Phase 3 - OVERRIDES: For each method with HAS_METHOD:
      - Walk parent's EXTENDS chain
      - If parent class has method with same name -> OVERRIDES edge
    """

    edges: list[Edge] = []

    # ------------------------------------------------------------------
    # Phase 1 -- EXTENDS / IMPLEMENTS from ParsedHeritage
    # ------------------------------------------------------------------
    for file_path, result in parse_results.items():
        for heritage in result.heritage:
            child_node = _find_node(graph, heritage.child_name, file_path)
            if child_node is None:
                continue

            # Resolve the parent name through the symbol table.
            resolutions = symbol_table.resolve(heritage.parent_name, file_path)
            if not resolutions:
                continue

            # Pick the highest-confidence resolution.
            parent_node_id, _reason, _confidence = max(
                resolutions, key=lambda r: r[2]
            )
            parent_node = graph.get_node(parent_node_id)

            # Determine edge type.
            if heritage.kind == "implements":
                edge_type = EdgeType.IMPLEMENTS
            elif parent_node is not None and parent_node.label == NodeLabel.INTERFACE:
                edge_type = EdgeType.IMPLEMENTS
            else:
                edge_type = EdgeType.EXTENDS

            edge = Edge(
                source_id=child_node.id,
                target_id=parent_node_id,
                type=edge_type,
                confidence=1.0,
            )
            edges.append(edge)
            graph.add_edge(edge)

    # ------------------------------------------------------------------
    # Phase 2 -- HAS_METHOD edges
    # ------------------------------------------------------------------
    for file_path, result in parse_results.items():
        # Build a mapping from class name -> class Node for this file.
        class_nodes: dict[str, Node] = {}
        for node in graph.iter_nodes():
            if node.file_path == file_path and node.label == NodeLabel.CLASS:
                class_nodes[node.name] = node

        # Walk all parsed symbols (flattened) and find methods with a parent_name.
        all_symbols = _collect_symbols(result.symbols)
        for symbol in all_symbols:
            if symbol.parent_name is None:
                continue
            if symbol.parent_name not in class_nodes:
                continue

            method_node = _find_node(graph, symbol.name, file_path)
            if method_node is None or method_node.label != NodeLabel.METHOD:
                continue

            class_node = class_nodes[symbol.parent_name]
            edge = Edge(
                source_id=class_node.id,
                target_id=method_node.id,
                type=EdgeType.HAS_METHOD,
                confidence=1.0,
            )
            edges.append(edge)
            graph.add_edge(edge)

    # ------------------------------------------------------------------
    # Phase 3 -- OVERRIDES edges
    # ------------------------------------------------------------------
    # Build a map: method_node_id -> owning class_node_id from HAS_METHOD edges.
    method_to_class: dict[str, str] = {}
    for edge in graph.get_edges_by_type(EdgeType.HAS_METHOD):
        method_to_class[edge.target_id] = edge.source_id

    for method_id, class_id in method_to_class.items():
        method_node = graph.get_node(method_id)
        if method_node is None:
            continue

        # Walk the EXTENDS chain from the owning class looking for a parent
        # class that has a method with the same name.
        parent_method = _walk_extends_for_override(
            graph, class_id, method_node.name
        )
        if parent_method is not None:
            edge = Edge(
                source_id=method_id,
                target_id=parent_method.id,
                type=EdgeType.OVERRIDES,
                confidence=1.0,
            )
            edges.append(edge)
            graph.add_edge(edge)

    return edges


def _walk_extends_for_override(
    graph: KnowledgeGraph,
    class_node_id: str,
    method_name: str,
    visited: set[str] | None = None,
) -> Node | None:
    """Walk the EXTENDS chain from *class_node_id* looking for a method named *method_name*.

    Returns the first matching parent method node, or ``None``.
    """
    if visited is None:
        visited = set()
    if class_node_id in visited:
        return None
    visited.add(class_node_id)

    for edge in graph.get_edges_from(class_node_id):
        if edge.type != EdgeType.EXTENDS:
            continue

        parent_class = graph.get_node(edge.target_id)
        if parent_class is None:
            continue

        # Check whether the parent class has a method with the target name
        # by inspecting HAS_METHOD edges from the parent class.
        for m_id in _get_class_methods(graph, edge.target_id):
            m_node = graph.get_node(m_id)
            if m_node is not None and m_node.name == method_name:
                return m_node

        # Recurse up the chain.
        result = _walk_extends_for_override(
            graph, edge.target_id, method_name, visited
        )
        if result is not None:
            return result

    return None
