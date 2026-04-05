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

# ── Name patterns that suggest an entry point ──────────────────────────
_ENTRY_PATTERN = re.compile(
    r"("
    r"^handle|^on[A-Z]|^process_|^do_|^perform_|^dispatch"
    r"|Controller$|Handler$|Service$|View$"
    r"|^main$|^run$|^start$|^execute$|^app$"
    r"|^get_|^post_|^put_|^delete_|^patch_"  # HTTP methods
    r"|^api_|^route_|^endpoint_|^view_"
    r"|^webhook|^task_|^worker_|^consume"
    r"|^test_|^setup$|^teardown$"  # test entry points
    r"|^create_|^update_|^delete_|^list_"  # CRUD
    r")",
    re.IGNORECASE,
)


@dataclass
class ProcessConfig:
    max_trace_depth: int = PROCESS_MAX_TRACE_DEPTH
    max_branching: int = PROCESS_MAX_BRANCHING
    max_processes: int = PROCESS_MAX_PROCESSES
    min_steps: int = PROCESS_MIN_STEPS


# ── Helpers ─────────────────────────────────────────────────────────────


def _bfs_traces(
    entry_id: str,
    calls_out: dict[str, list[str]],
    cfg: ProcessConfig,
) -> list[list[str]]:
    """BFS from *entry_id*, return all traces of length >= min_steps."""
    traces: list[list[str]] = []
    queue: list[tuple[str, list[str]]] = [(entry_id, [entry_id])]
    max_traces = cfg.max_branching * 3

    while queue and len(traces) < max_traces:
        current, path = queue.pop(0)
        callees = calls_out.get(current, [])

        if not callees or len(path) >= cfg.max_trace_depth:
            if len(path) >= cfg.min_steps:
                traces.append(path)
        else:
            for callee in callees[: cfg.max_branching]:
                if callee not in path:  # avoid cycles
                    queue.append((callee, path + [callee]))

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
    """Detect execution flows.  Returns (Process nodes, STEP_IN_PROCESS edges).

    Algorithm
    ---------
    1. Build call adjacency from CALLS edges.
    2. Score & rank entry points (no internal callers).
    3. BFS trace from each entry point.
    3b. Coverage pass for uncovered call-graph nodes.
    3c. Import-flow pass for nodes with no call edges.
    4. Deduplicate traces (keep longest per entry/terminal pair).
    5. Create Process nodes and STEP_IN_PROCESS edges.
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
    # 2. Find & score entry points (no internal callers)
    # ------------------------------------------------------------------
    entry_scores: list[tuple[str, int]] = []
    for nid in callable_ids:
        node = graph.get_node(nid)
        if node is None:
            continue

        internal_callers = len(calls_in.get(nid, []))
        score = 0

        # No internal callers = strong entry point signal
        if internal_callers == 0:
            score += 4
        elif internal_callers <= 2:
            score += 1  # few callers — still potentially an entry point

        if node.is_exported:
            score += 3
        if _ENTRY_PATTERN.search(node.name):
            score += 2
        if node.signature and "@" in (node.docstring or ""):
            score += 1  # heuristic: decorated

        # Only consider nodes with some entry-point signal
        if score >= 3:
            entry_scores.append((nid, score))

    # Sort by score descending (stable sort keeps discovery order for ties)
    entry_scores.sort(key=lambda pair: pair[1], reverse=True)

    # ------------------------------------------------------------------
    # 3. BFS trace from top entry points (quality pass)
    # ------------------------------------------------------------------
    all_traces: list[list[str]] = []
    covered_nodes: set[str] = set()

    for entry_id, _score in entry_scores[:cfg.max_processes]:
        traces = _bfs_traces(entry_id, calls_out, cfg)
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
    # 4. Deduplicate: keep longest per (entry, terminal) pair
    # ------------------------------------------------------------------
    best: dict[tuple[str, str], list[str]] = {}
    for trace in all_traces:
        key = (trace[0], trace[-1])
        if key not in best or len(trace) > len(best[key]):
            best[key] = trace

    unique_traces = list(best.values())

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
            process_type=process_type,
            step_count=len(trace),
            entry_point_id=trace[0],
            terminal_id=trace[-1],
        )
        process_nodes.append(process_node)

        # ------------------------------------------------------------------
        # 6. Create STEP_IN_PROCESS edges (1-indexed)
        # ------------------------------------------------------------------
        for step_idx, node_id in enumerate(trace, start=1):
            step_edges.append(
                Edge(
                    source_id=process_id,
                    target_id=node_id,
                    type=EdgeType.STEP_IN_PROCESS,
                    step=step_idx,
                )
            )

    return process_nodes, step_edges
