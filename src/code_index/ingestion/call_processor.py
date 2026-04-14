"""Trace function/method calls and produce CALLS edges in the knowledge graph."""

from __future__ import annotations

from pathlib import Path

from code_index.config import CALLABLE_LABELS, CONFIDENCE_WEAK, EdgeType
from code_index.graph.models import Edge, KnowledgeGraph, Node
from code_index.ingestion.import_resolver import SymbolTable
from code_index.ingestion.parser_base import ParseResult


def _pick_best_candidate(
    candidates: list[tuple[str, str, float]],
    from_file: str,
    graph: KnowledgeGraph,
    symbol_table: SymbolTable,
) -> tuple[str, str, float] | None:
    """Pick the best candidate when multiple match.

    Strategy:
    1. Sort by confidence descending (same-file > import-resolved > fuzzy).
    2. If the top tier has exactly one candidate, use it.
    3. If multiple at the same tier, prefer the one from a file that
       *from_file* imports (check the import_map).
    4. If still ambiguous, prefer the one in the same directory.
    5. If still ambiguous, take the highest-confidence one (first match wins).
    """
    if not candidates:
        return None

    # Sort by confidence descending
    sorted_cands = sorted(candidates, key=lambda c: c[2], reverse=True)
    top_confidence = sorted_cands[0][2]

    # Filter to top tier
    top_tier = [c for c in sorted_cands if c[2] == top_confidence]
    if len(top_tier) == 1:
        return top_tier[0]

    # Check which candidates are from imported files
    imported_files: set[str] = set()
    file_imports = symbol_table.import_map.get(from_file, {})
    for _local_name, (source_file, _orig_name) in file_imports.items():
        imported_files.add(source_file)

    from_imported = []
    for node_id, reason, confidence in top_tier:
        node = graph.get_node(node_id)
        if node and node.file_path in imported_files:
            from_imported.append((node_id, reason, confidence))

    if len(from_imported) == 1:
        return from_imported[0]
    if from_imported:
        # Multiple from imported files — still better than fuzzy. Take first.
        return from_imported[0]

    # Prefer same directory
    from_dir = str(Path(from_file).parent)
    same_dir = []
    for node_id, reason, confidence in top_tier:
        node = graph.get_node(node_id)
        if node and node.file_path and str(Path(node.file_path).parent) == from_dir:
            same_dir.append((node_id, reason, confidence))

    if len(same_dir) == 1:
        return same_dir[0]

    # Give up on disambiguation — take the first at highest confidence
    # but lower the confidence to indicate ambiguity
    node_id, reason, confidence = sorted_cands[0]
    return (node_id, "ambiguous-best", min(confidence, CONFIDENCE_WEAK))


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
        if node.label not in CALLABLE_LABELS:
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

    * same-file:       0.95 (definite)
    * import-resolved:  0.75 (strong)
    * fuzzy-global:     0.35 (weak)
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
                if node is not None and node.label in CALLABLE_LABELS:
                    callable_candidates.append((node_id, reason, confidence))

            # --- Step 4: pick the best candidate ----------------------------
            if not callable_candidates:
                continue

            if len(callable_candidates) == 1:
                callee_node_id, reason, confidence = callable_candidates[0]
            else:
                # Multiple candidates — disambiguate by confidence tier:
                # 1. Prefer same-file (1.0) and import-resolved (0.8) over fuzzy (0.5)
                # 2. Among same tier, prefer the one whose file is imported by this file
                best = _pick_best_candidate(
                    callable_candidates, file_path, graph, symbol_table
                )
                if best is None:
                    continue
                callee_node_id, reason, confidence = best

            # Find the enclosing caller function/method.
            caller_node = _find_enclosing_function(graph, file_path, call.line)
            if caller_node is None:
                continue

            edges.append(
                Edge(
                    source_id=caller_node.id,
                    target_id=callee_node_id,
                    type=EdgeType.CALLS,
                    confidence=confidence,
                    reason=reason,
                )
            )

    return edges
