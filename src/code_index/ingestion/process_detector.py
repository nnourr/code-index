"""Detect execution-flow processes from CALLS and IMPORTS edges in a KnowledgeGraph."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

from code_index.config import (
    EdgeType,
    NodeLabel,
    PROCESS_MAX_BRANCHING,
    PROCESS_MAX_PROCESSES,
    PROCESS_MAX_TRACE_DEPTH,
    PROCESS_MIN_STEPS,
    SYMBOL_LABELS,
)
from code_index.graph.models import Edge, KnowledgeGraph, Node, make_node_id

# ── Weighted entry-point scoring rubric ────────────────────────────────
# Each category has (compiled regex, weight). Higher total = more likely entry.
_ENTRY_SIGNALS: list[tuple[str, re.Pattern, int]] = [
    ("cli_entry", re.compile(r"^(main|run|cli|app|execute)$"), 4),
    ("http_handler", re.compile(r"^(get|post|put|delete|patch|head|options)_"), 3),
    ("event_handler", re.compile(r"^on_[a-z]|^handle_[a-z]"), 3),
    ("class_suffix", re.compile(r"(Controller|Handler|View|Endpoint|Router)$"), 2),
    ("lifecycle", re.compile(r"^(setup|teardown|init|cleanup|dispose|close)$"), 2),
    ("worker", re.compile(r"^(worker|task|job|consume|process)_"), 2),
    ("test_entry", re.compile(r"^test_"), 1),
]


def _name_signal_score(name: str) -> int:
    """Sum weights of all matching entry-point signal patterns."""
    total = 0
    for _category, pattern, weight in _ENTRY_SIGNALS:
        if pattern.search(name):
            total += weight
    return total


@dataclass
class ProcessConfig:
    max_trace_depth: int = PROCESS_MAX_TRACE_DEPTH
    max_branching: int = PROCESS_MAX_BRANCHING
    max_processes: int = PROCESS_MAX_PROCESSES
    min_steps: int = PROCESS_MIN_STEPS


# ── Helpers ─────────────────────────────────────────────────────────────


def _dfs_traces(
    entry_id: str,
    calls_out: dict[str, list[str]],
    cfg: ProcessConfig,
) -> list[list[str]]:
    """DFS from *entry_id*, return all traces of length >= min_steps.

    DFS produces deeper, more focused traces than BFS — it follows
    a single execution path to its end before branching.
    """
    traces: list[list[str]] = []
    max_traces = cfg.max_branching * 3
    # Stack-based DFS: (current_node, path_so_far)
    stack: list[tuple[str, list[str]]] = [(entry_id, [entry_id])]

    while stack and len(traces) < max_traces:
        current, path = stack.pop()  # pop from end = DFS
        callees = calls_out.get(current, [])

        if not callees or len(path) >= cfg.max_trace_depth:
            if len(path) >= cfg.min_steps:
                traces.append(path)
        else:
            for callee in callees[: cfg.max_branching]:
                if callee not in path:  # avoid cycles
                    stack.append((callee, path + [callee]))

    return traces


def _trace_through_node(
    node_id: str,
    calls_out: dict[str, list[str]],
    calls_in: dict[str, list[str]],
    cfg: ProcessConfig,
) -> list[str] | None:
    """Build a trace that passes through *node_id*.

    Walks backward to find a root, then forward to find a terminal.
    """
    # Walk backward (up to half the max depth) to find a root
    backward: list[str] = [node_id]
    visited: set[str] = {node_id}
    current = node_id
    for _ in range(cfg.max_trace_depth // 2):
        callers = calls_in.get(current, [])
        if not callers:
            break
        parent = callers[0]
        if parent in visited:
            break
        backward.insert(0, parent)
        visited.add(parent)
        current = parent

    # Walk forward from node_id
    forward: list[str] = []
    current = node_id
    for _ in range(cfg.max_trace_depth // 2):
        callees = calls_out.get(current, [])
        if not callees:
            break
        child = next((c for c in callees if c not in visited), None)
        if child is None:
            break
        forward.append(child)
        visited.add(child)
        current = child

    trace = backward + forward
    return trace if len(trace) >= cfg.min_steps else None


def _build_import_adjacency(
    graph: KnowledgeGraph,
    call_graph_ids: set[str],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Build adjacency for symbols connected by IMPORTS but not CALLS.

    When File A imports File B, we create edges from exported symbols in A
    to exported symbols in B.  This captures React component trees, utility
    chains, and other patterns invisible to the call graph.

    Returns ``(imports_out, imports_in)`` — only for nodes NOT already in
    the call graph.
    """
    # file_path -> [symbol node ids in that file]
    file_symbols: dict[str, list[str]] = defaultdict(list)
    symbol_labels = SYMBOL_LABELS

    for node in graph.iter_nodes():
        if node.label in symbol_labels and node.file_path:
            file_symbols[node.file_path].append(node.id)

    # file node id -> file_path
    file_id_to_path: dict[str, str] = {}
    for node in graph.iter_nodes():
        if node.label == "File" and node.file_path:
            file_id_to_path[node.id] = node.file_path

    # Build file-level import graph: source_file_path -> [target_file_paths]
    file_imports: dict[str, list[str]] = defaultdict(list)
    for edge in graph.get_edges_by_type(EdgeType.IMPORTS):
        src_path = file_id_to_path.get(edge.source_id)
        tgt_path = file_id_to_path.get(edge.target_id)
        if src_path and tgt_path:
            file_imports[src_path].append(tgt_path)

    # For each import relationship, connect the top exported symbol in the
    # importing file to the top exported symbol in the imported file.
    imports_out: dict[str, list[str]] = defaultdict(list)
    imports_in: dict[str, list[str]] = defaultdict(list)

    for src_file, tgt_files in file_imports.items():
        src_symbols = file_symbols.get(src_file, [])
        # Pick exported symbols, preferring those NOT in call graph
        src_exported = [
            sid for sid in src_symbols
            if sid not in call_graph_ids
            and (n := graph.get_node(sid)) is not None
            and n.is_exported
        ]
        if not src_exported:
            src_exported = [
                sid for sid in src_symbols
                if sid not in call_graph_ids
            ]
        if not src_exported:
            continue

        for tgt_file in tgt_files:
            tgt_symbols = file_symbols.get(tgt_file, [])
            tgt_exported = [
                sid for sid in tgt_symbols
                if (n := graph.get_node(sid)) is not None
                and n.is_exported
            ]
            if not tgt_exported:
                tgt_exported = tgt_symbols[:3]
            if not tgt_exported:
                continue

            # Connect first src symbol -> each target exported symbol
            src_id = src_exported[0]
            for tgt_id in tgt_exported[:3]:
                if src_id != tgt_id:
                    imports_out[src_id].append(tgt_id)
                    imports_in[tgt_id].append(src_id)

    return imports_out, imports_in


# ── Public API ──────────────────────────────────────────────────────────


def detect_processes(
    graph: KnowledgeGraph,
    community_memberships: dict[str, str] | None = None,  # node_id -> community_id
    config: ProcessConfig | None = None,
    on_progress: Callable | None = None,
) -> tuple[list[Node], list[Edge]]:
    """Detect execution flows.  Returns (Process nodes, PARTICIPATES_IN edges).

    Algorithm
    ---------
    1. Build call adjacency from CALLS edges.
    2. Score & rank entry points via weighted rubric (multiplicative model).
    3. DFS trace from each entry point (deeper, more focused traces).
    3b. Coverage pass for uncovered call-graph nodes.
    3c. Import-flow pass for nodes with no call edges.
    4. Deduplicate traces via Jaccard similarity (>70% overlap = redundant).
    5. Create Process nodes and PARTICIPATES_IN edges.
    """
    cfg = config or ProcessConfig()

    # ------------------------------------------------------------------
    # 1. Build call adjacency
    # ------------------------------------------------------------------
    calls_out: dict[str, list[str]] = defaultdict(list)
    calls_in: dict[str, list[str]] = defaultdict(list)

    for edge in graph.get_edges_by_type(EdgeType.CALLS):
        calls_out[edge.source_id].append(edge.target_id)
        calls_in[edge.target_id].append(edge.source_id)

    callable_ids: set[str] = set(calls_out) | set(calls_in)

    # ------------------------------------------------------------------
    # 2. Find & score entry points (multiplicative model)
    # ------------------------------------------------------------------
    entry_scores: list[tuple[str, float]] = []
    for nid in callable_ids:
        node = graph.get_node(nid)
        if node is None:
            continue

        # Base score from name pattern matching (weighted rubric)
        base = max(_name_signal_score(node.name), 1)

        # Multiplicative modifiers
        export_mult = 2.0 if node.is_exported else 1.0

        internal_callers = len(calls_in.get(nid, []))
        if internal_callers == 0:
            caller_mult = 3.0  # no callers = strong entry signal
        elif internal_callers <= 2:
            caller_mult = 1.5
        else:
            caller_mult = 0.3  # many callers = unlikely entry point

        score = base * export_mult * caller_mult

        # Only consider nodes with meaningful entry-point signal
        if score >= 3.0:
            entry_scores.append((nid, score))

    # Sort by score descending (stable sort keeps discovery order for ties)
    entry_scores.sort(key=lambda pair: pair[1], reverse=True)

    # ------------------------------------------------------------------
    # 3. DFS trace from top entry points (quality pass)
    # ------------------------------------------------------------------
    all_traces: list[list[str]] = []
    covered_nodes: set[str] = set()

    for entry_id, _score in entry_scores[:cfg.max_processes]:
        traces = _dfs_traces(entry_id, calls_out, cfg)
        all_traces.extend(traces)
        for t in traces:
            covered_nodes.update(t)

        if on_progress is not None:
            on_progress(len(all_traces))

    # ------------------------------------------------------------------
    # 3b. Coverage pass: pick up uncovered nodes
    # ------------------------------------------------------------------
    # For nodes in the call graph that aren't in any trace yet,
    # find the best trace through them.
    uncovered = callable_ids - covered_nodes
    # Sort uncovered by outgoing call count (more connected = more valuable)
    uncovered_ranked = sorted(
        uncovered,
        key=lambda nid: len(calls_out.get(nid, [])),
        reverse=True,
    )

    for nid in uncovered_ranked:
        if len(all_traces) >= cfg.max_processes * 3:
            break
        # Trace backward to find an entry point, then forward
        trace = _trace_through_node(nid, calls_out, calls_in, cfg)
        if trace and len(trace) >= cfg.min_steps:
            all_traces.append(trace)
            covered_nodes.update(trace)

    # ------------------------------------------------------------------
    # 3c. Import-flow pass: trace through import edges for isolated nodes
    # ------------------------------------------------------------------
    all_symbol_ids = set()
    for node in graph.iter_nodes():
        if node.label in SYMBOL_LABELS:
            all_symbol_ids.add(node.id)

    still_uncovered = all_symbol_ids - covered_nodes
    if still_uncovered:
        imports_out, imports_in = _build_import_adjacency(graph, callable_ids)
        import_connected = set(imports_out) | set(imports_in)
        import_candidates = still_uncovered & import_connected

        # BFS from import-connected nodes
        for nid in import_candidates:
            if nid in covered_nodes:
                continue
            if len(all_traces) >= cfg.max_processes * 4:
                break
            trace = _trace_through_node(nid, imports_out, imports_in, cfg)
            if trace and len(trace) >= cfg.min_steps:
                all_traces.append(trace)
                covered_nodes.update(trace)

    if on_progress is not None:
        on_progress(len(all_traces))

    # ------------------------------------------------------------------
    # 4. Deduplicate via Jaccard similarity merging
    # ------------------------------------------------------------------
    # Sort by length descending so longer traces are kept when merging.
    all_traces.sort(key=len, reverse=True)
    unique_traces: list[list[str]] = []
    trace_sets: list[set[str]] = []

    for trace in all_traces:
        t_set = set(trace)
        is_redundant = False
        for existing_set in trace_sets:
            # Jaccard similarity: |intersection| / |union|
            intersection = len(t_set & existing_set)
            union = len(t_set | existing_set)
            if union > 0 and intersection / union > 0.7:
                is_redundant = True
                break
        if not is_redundant:
            unique_traces.append(trace)
            trace_sets.append(t_set)

    # Cap at max_processes
    unique_traces = unique_traces[:cfg.max_processes]

    # ------------------------------------------------------------------
    # 5. Create Process nodes
    # ------------------------------------------------------------------
    process_nodes: list[Node] = []
    step_edges: list[Edge] = []

    for trace in unique_traces:
        entry_node = graph.get_node(trace[0])
        terminal_node = graph.get_node(trace[-1])
        if entry_node is None or terminal_node is None:
            continue

        process_name = f"{entry_node.name} -> {terminal_node.name}"
        process_id = make_node_id(
            file_path="", name=process_name, label=NodeLabel.PROCESS, start_line=None
        )

        # Determine process type
        process_type = "intra_community"
        if community_memberships is not None:
            communities = {
                community_memberships[nid]
                for nid in trace
                if nid in community_memberships
            }
            if len(communities) >= 2:
                process_type = "cross_community"

        process_node = Node(
            id=process_id,
            name=process_name,
            label=NodeLabel.PROCESS,
            properties={
                "process_type": process_type,
                "step_count": len(trace),
                "entry_point_id": trace[0],
                "terminal_id": trace[-1],
            },
        )
        process_nodes.append(process_node)

        # ------------------------------------------------------------------
        # 6. Create PARTICIPATES_IN edges (1-indexed)
        # ------------------------------------------------------------------
        for step_idx, node_id in enumerate(trace, start=1):
            step_edges.append(
                Edge(
                    source_id=process_id,
                    target_id=node_id,
                    type=EdgeType.PARTICIPATES_IN,
                    step=step_idx,
                )
            )

    return process_nodes, step_edges
