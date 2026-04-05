"""Evaluate process detection quality.

A good process should:
1. START FROM A REAL ENTRY POINT — route handler, CLI command, main(), not internal helper
2. BE NON-REDUNDANT — not a subset of another process
3. CROSS FILE BOUNDARIES — single-file processes are trivial
4. HAVE MEANINGFUL LENGTH — not too short (< 3 steps = trivial) or too long (> 15 = noise)
5. COVER IMPORTANT CODE — exported/public functions should appear in processes
"""

from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from code_index.graph.models import KnowledgeGraph, Node
from code_index.storage.db import IndexDatabase


# Patterns that indicate real entry points
ENTRY_POINT_PATTERNS = {
    "route", "handler", "endpoint", "view", "controller",
    "command", "main", "app", "webhook", "api", "service",
    "task", "worker", "consumer", "subscriber",
}


@dataclass
class ProcessEvalResult:
    """Scores for process detection quality. All scores 0-1 (higher = better)."""

    total_processes: int
    total_callable_symbols: int  # functions + methods
    coverage: float  # fraction of callables appearing in at least one process

    # Quality scores (0-1)
    entry_point_quality: float  # fraction of processes starting from real entry points
    cross_file_score: float  # fraction of processes spanning 2+ files
    length_balance_score: float  # fraction in sweet spot (3-15 steps)
    uniqueness_score: float  # 1 - (redundant_processes / total)
    export_coverage: float  # fraction of exported symbols in at least one process

    # Derived
    overall_score: float = field(init=False)

    # Details
    length_distribution: dict = field(default_factory=dict)
    sample_good_processes: list = field(default_factory=list)
    sample_bad_processes: list = field(default_factory=list)

    def __post_init__(self):
        weights = {
            "entry_point": 0.25,
            "cross_file": 0.20,
            "length_balance": 0.15,
            "uniqueness": 0.15,
            "export_coverage": 0.15,
            "coverage": 0.10,
        }
        self.overall_score = (
            weights["entry_point"] * self.entry_point_quality
            + weights["cross_file"] * self.cross_file_score
            + weights["length_balance"] * self.length_balance_score
            + weights["uniqueness"] * self.uniqueness_score
            + weights["export_coverage"] * self.export_coverage
            + weights["coverage"] * self.coverage
        )


def eval_processes(db: IndexDatabase) -> ProcessEvalResult:
    """Run process quality evaluation against an indexed repo."""
    graph = db.load_graph_to_memory()

    process_nodes = [n for n in graph.iter_nodes() if n.label == "Process"]
    callable_nodes = [
        n for n in graph.iter_nodes() if n.label in ("Function", "Method")
    ]
    exported_nodes = [n for n in callable_nodes if n.is_exported]

    if not process_nodes:
        return ProcessEvalResult(
            total_processes=0,
            total_callable_symbols=len(callable_nodes),
            coverage=0.0,
            entry_point_quality=0.0,
            cross_file_score=0.0,
            length_balance_score=0.0,
            uniqueness_score=0.0,
            export_coverage=0.0,
            length_distribution={},
        )

    # Build process traces: process_id -> [(step, node_id)]
    traces: dict[str, list[tuple[int, str]]] = {}
    for proc in process_nodes:
        steps = []
        for edge in graph.get_edges_from(proc.id):
            if edge.type == "STEP_IN_PROCESS":
                steps.append((edge.step or 0, edge.target_id))
        steps.sort(key=lambda x: x[0])
        traces[proc.id] = steps

    # All symbols participating in any process
    symbols_in_processes: set[str] = set()
    for steps in traces.values():
        for _, nid in steps:
            symbols_in_processes.add(nid)

    # --- Coverage ---
    callable_ids = {n.id for n in callable_nodes}
    covered = symbols_in_processes & callable_ids
    coverage = len(covered) / len(callable_ids) if callable_ids else 0.0

    # --- Export coverage ---
    exported_ids = {n.id for n in exported_nodes}
    exported_covered = symbols_in_processes & exported_ids
    export_coverage = len(exported_covered) / len(exported_ids) if exported_ids else 0.0

    # --- Per-process metrics ---
    entry_point_scores: list[float] = []
    cross_file_scores: list[float] = []
    lengths: list[int] = []
    process_details: list[tuple[float, str, int, list[str]]] = []

    for proc in process_nodes:
        steps = traces.get(proc.id, [])
        if not steps:
            continue

        length = len(steps)
        lengths.append(length)

        # ENTRY POINT QUALITY: does the first step look like a real entry point?
        entry_id = steps[0][1]
        entry_node = graph.get_node(entry_id)
        entry_score = 0.0
        if entry_node:
            name_lower = entry_node.name.lower()
            # Check against patterns
            if any(p in name_lower for p in ENTRY_POINT_PATTERNS):
                entry_score = 1.0
            elif entry_node.is_exported:
                entry_score = 0.7
            elif not entry_node.name.startswith("_"):
                entry_score = 0.3
        entry_point_scores.append(entry_score)

        # CROSS-FILE: how many distinct files does this process span?
        files_in_process: set[str] = set()
        for _, nid in steps:
            node = graph.get_node(nid)
            if node and node.file_path:
                files_in_process.add(node.file_path)
        cross_file = 1.0 if len(files_in_process) >= 2 else 0.0
        cross_file_scores.append(cross_file)

        # Track for samples
        step_names = []
        for _, nid in steps:
            node = graph.get_node(nid)
            step_names.append(node.name if node else "?")

        score = entry_score * 0.4 + cross_file * 0.3 + (1.0 if 3 <= length <= 15 else 0.3) * 0.3
        process_details.append((score, proc.name, length, step_names[:6]))

    # --- Length balance ---
    if lengths:
        good_length = sum(1 for l in lengths if 3 <= l <= 15) / len(lengths)
    else:
        good_length = 0.0

    # --- Uniqueness: detect subset processes ---
    trace_sets = []
    for proc_id, steps in traces.items():
        node_set = frozenset(nid for _, nid in steps)
        trace_sets.append(node_set)

    redundant = 0
    for i, ts in enumerate(trace_sets):
        for j, other in enumerate(trace_sets):
            if i != j and ts < other:  # strict subset
                redundant += 1
                break

    uniqueness = 1.0 - (redundant / len(trace_sets)) if trace_sets else 1.0

    # --- Length distribution ---
    length_buckets = {"2-3": 0, "4-6": 0, "7-10": 0, "11-15": 0, "15+": 0}
    for l in lengths:
        if l <= 3:
            length_buckets["2-3"] += 1
        elif l <= 6:
            length_buckets["4-6"] += 1
        elif l <= 10:
            length_buckets["7-10"] += 1
        elif l <= 15:
            length_buckets["11-15"] += 1
        else:
            length_buckets["15+"] += 1

    # Sort for best/worst samples
    process_details.sort(key=lambda x: x[0])
    bad_samples = [
        {"name": p[1], "length": p[2], "steps": p[3], "score": round(p[0], 3)}
        for p in process_details[:3]
    ]
    good_samples = [
        {"name": p[1], "length": p[2], "steps": p[3], "score": round(p[0], 3)}
        for p in process_details[-3:]
    ]

    return ProcessEvalResult(
        total_processes=len(process_nodes),
        total_callable_symbols=len(callable_nodes),
        coverage=coverage,
        entry_point_quality=statistics.mean(entry_point_scores) if entry_point_scores else 0.0,
        cross_file_score=statistics.mean(cross_file_scores) if cross_file_scores else 0.0,
        length_balance_score=good_length,
        uniqueness_score=uniqueness,
        export_coverage=export_coverage,
        length_distribution=length_buckets,
        sample_good_processes=good_samples,
        sample_bad_processes=bad_samples,
    )
