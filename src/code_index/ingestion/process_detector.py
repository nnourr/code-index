"""Detect execution-flow processes from CALLS edges in a KnowledgeGraph."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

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
    max_trace_depth: int = 12
    max_branching: int = 8
    max_processes: int = 500
    min_steps: int = 2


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
    4. Deduplicate traces (drop subsets, keep longest per entry/terminal pair).
    5. Create Process nodes and STEP_IN_PROCESS edges.
    """
    cfg = config or ProcessConfig()

    # ------------------------------------------------------------------
    # 1. Build call adjacency
    # ------------------------------------------------------------------
    calls_out: dict[str, list[str]] = defaultdict(list)
    calls_in: dict[str, list[str]] = defaultdict(list)

    for edge in graph.get_edges_by_type("CALLS"):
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
    # 3. BFS trace from each entry point
    # ------------------------------------------------------------------
    all_traces: list[list[str]] = []

    for entry_id, _score in entry_scores:
        if len(all_traces) >= cfg.max_processes:
            break

        traces: list[list[str]] = []
        queue: list[tuple[str, list[str]]] = [(entry_id, [entry_id])]
        max_traces_per_entry = cfg.max_branching * 3

        while queue and len(traces) < max_traces_per_entry:
            current, path = queue.pop(0)
            callees = calls_out.get(current, [])

            if not callees or len(path) >= cfg.max_trace_depth:
                if len(path) >= cfg.min_steps:
                    traces.append(path)
            else:
                for callee in callees[: cfg.max_branching]:
                    if callee not in path:  # avoid cycles
                        queue.append((callee, path + [callee]))

        all_traces.extend(traces)

        if on_progress is not None:
            on_progress(len(all_traces))

    # ------------------------------------------------------------------
    # 4. Deduplicate: drop subset traces, keep longest per (entry, terminal)
    # ------------------------------------------------------------------
    # Remove strict subsets
    trace_sets = [set(t) for t in all_traces]
    non_subset: list[list[str]] = []
    for i, trace in enumerate(all_traces):
        is_subset = False
        for j, other in enumerate(all_traces):
            if i != j and len(other) > len(trace) and trace_sets[i] <= trace_sets[j]:
                is_subset = True
                break
        if not is_subset:
            non_subset.append(trace)

    # Keep longest per (entry, terminal) pair
    best: dict[tuple[str, str], list[str]] = {}
    for trace in non_subset:
        key = (trace[0], trace[-1])
        if key not in best or len(trace) > len(best[key]):
            best[key] = trace

    unique_traces = list(best.values())

    # Cap at max_processes
    unique_traces = unique_traces[: cfg.max_processes]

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
            file_path="", name=process_name, label="Process", start_line=None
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
            label="Process",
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
                    type="STEP_IN_PROCESS",
                    step=step_idx,
                )
            )

    return process_nodes, step_edges
