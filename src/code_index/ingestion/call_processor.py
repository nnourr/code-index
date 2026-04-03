"""Trace function/method calls and produce CALLS edges in the knowledge graph."""

from __future__ import annotations

from code_index.graph.models import Edge, KnowledgeGraph, Node
from code_index.ingestion.import_resolver import SymbolTable
from code_index.ingestion.parser_base import ParseResult

CALLABLE_KINDS = {"Function", "Method", "Class"}


def _find_enclosing_function(
    graph: KnowledgeGraph,
    file_path: str,
    line: int,
) -> Node | None:
    """Return the Function/Method node whose range contains *line*, or ``None``.

    Iterates all graph nodes belonging to *file_path* and returns the one
    whose ``start_line <= line <= end_line`` and whose label is
    ``Function`` or ``Method``.  When multiple nodes match (e.g. nested
    functions), the narrowest enclosing range wins.
    """
    best: Node | None = None
    best_span: int | None = None

    for node in graph.iter_nodes():
        if node.file_path != file_path:
            continue
        if node.label not in ("Function", "Method"):
            continue
        if node.start_line is None or node.end_line is None:
            continue
        if node.start_line <= line <= node.end_line:
            span = node.end_line - node.start_line
            if best_span is None or span < best_span:
                best = node
                best_span = span

    return best


def process_calls(
    graph: KnowledgeGraph,
    parse_results: dict[str, ParseResult],
    symbol_table: SymbolTable,
) -> list[Edge]:
    """Trace function/method calls.  Returns CALLS edges with confidence scores.

    Per file, per ``ParsedCall``:

    1. Resolve ``callee_name`` via ``symbol_table.resolve(name, current_file)``
       -- returns candidates with tier-based confidence.
    2. If ``receiver`` is present (method call), look up the receiver type and
       filter candidates to methods of that type/class.
    3. Filter candidates to callable kinds (Function, Method, Class).
    4. If exactly one candidate remains, create a CALLS edge.
       If zero or multiple remain, skip (ambiguous).

    The calling function is determined by finding the node whose
    ``start_line <= call.line <= end_line`` with label in
    ``{Function, Method}``.

    Confidence tiers (from ``SymbolTable.resolve``):

    * same-file:       1.0
    * import-resolved:  0.8
    * fuzzy-global:     0.5
    """
    edges: list[Edge] = []

    for file_path, parse_result in parse_results.items():
        for call in parse_result.calls:
            # --- Step 1: resolve the callee name ----------------------------
            candidates = symbol_table.resolve(call.callee_name, file_path)
            if not candidates:
                continue

            # --- Step 2: if receiver present, filter to methods of that
            #     receiver's class/type -----------------------------------
            if call.receiver is not None:
                receiver_candidates = symbol_table.resolve(
                    call.receiver, file_path
                )
                # Collect file paths of Class nodes that the receiver
                # resolves to so we can narrow method candidates.
                receiver_files: set[str] = set()
                for r_node_id, _r_reason, _r_conf in receiver_candidates:
                    r_node = graph.get_node(r_node_id)
                    if r_node is not None and r_node.label == "Class" and r_node.file_path:
                        receiver_files.add(r_node.file_path)

                if receiver_files:
                    filtered: list[tuple[str, str, float]] = []
                    for node_id, reason, confidence in candidates:
                        node = graph.get_node(node_id)
                        if node is None:
                            continue
                        if node.label == "Method" and node.file_path in receiver_files:
                            filtered.append((node_id, reason, confidence))
                    candidates = filtered

            # --- Step 3: filter to callable kinds ---------------------------
            callable_candidates: list[tuple[str, str, float]] = []
            for node_id, reason, confidence in candidates:
                node = graph.get_node(node_id)
                if node is not None and node.label in CALLABLE_KINDS:
                    callable_candidates.append((node_id, reason, confidence))

            # --- Step 4: require exactly one candidate ----------------------
            if len(callable_candidates) != 1:
                continue

            callee_node_id, reason, confidence = callable_candidates[0]

            # Find the enclosing caller function/method.
            caller_node = _find_enclosing_function(graph, file_path, call.line)
            if caller_node is None:
                continue

            edges.append(
                Edge(
                    source_id=caller_node.id,
                    target_id=callee_node_id,
                    type="CALLS",
                    confidence=confidence,
                    reason=reason,
                )
            )

    return edges
