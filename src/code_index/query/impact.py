"""Impact analysis via BFS traversal of the knowledge graph."""

from __future__ import annotations

from code_index.config import (
    EdgeType,
    IMPACT_SKIP_EDGE_TYPES,
    RISK_CRITICAL_DEPENDENTS,
    RISK_CRITICAL_PROCESSES,
    RISK_HIGH_DEPENDENTS,
    RISK_HIGH_PROCESSES,
    RISK_MEDIUM_DEPENDENTS,
)
from code_index.graph.models import KnowledgeGraph
from code_index.query.helpers import node_to_dict, resolve_node
from code_index.storage.db import IndexDatabase


def analyse_impact(
    db: IndexDatabase,
    graph: KnowledgeGraph,
    target: str,
    direction: str = "upstream",
    max_depth: int = 5,
    include_tests: bool = False,
    min_confidence: float = 0.5,
) -> dict:
    """BFS impact analysis with depth grouping.

    *target* can be a node name or node ID.
    *direction*: ``"upstream"`` follows incoming edges (what depends on target),
    ``"downstream"`` follows outgoing edges (what target depends on).
    """
    root = resolve_node(db, name=target, uid=target)
    if root is None:
        return {
            "target": target,
            "risk": "UNKNOWN",
            "depth_groups": {},
            "total_affected": 0,
            "affected_processes": [],
        }

    visited: set[str] = {root.id}
    frontier: list[str] = [root.id]
    depth_groups: dict[int, list[dict]] = {}
    affected_processes: list[dict] = []
    seen_processes: set[str] = set()

    for depth in range(1, max_depth + 1):
        next_frontier: list[str] = []
        level_nodes: list[dict] = []

        for node_id in frontier:
            edges = (
                graph.get_edges_to(node_id)
                if direction == "upstream"
                else graph.get_edges_from(node_id)
            )

            for edge in edges:
                neighbour_id = (
                    edge.source_id if direction == "upstream" else edge.target_id
                )
                if neighbour_id in visited:
                    continue
                if edge.confidence < min_confidence:
                    continue
                if edge.type in IMPACT_SKIP_EDGE_TYPES:
                    continue

                neighbour = graph.get_node(neighbour_id)
                if neighbour is None:
                    continue

                if not include_tests and neighbour.file_path:
                    fp_lower = neighbour.file_path.lower()
                    if "test" in fp_lower or "spec" in fp_lower:
                        continue

                visited.add(neighbour_id)
                next_frontier.append(neighbour_id)
                level_nodes.append({
                    "node_id": neighbour.id,
                    "name": neighbour.name,
                    "label": neighbour.label,
                    "file_path": neighbour.file_path,
                    "edge_type": edge.type,
                    "confidence": edge.confidence,
                })

                # Collect process participation inline
                for pe in graph.get_edges_to(neighbour_id):
                    if pe.type == EdgeType.STEP_IN_PROCESS and pe.source_id not in seen_processes:
                        proc = graph.get_node(pe.source_id)
                        if proc is not None:
                            seen_processes.add(proc.id)
                            affected_processes.append({
                                "process_id": proc.id,
                                "process_name": proc.name,
                                "process_type": proc.process_type,
                            })

        if level_nodes:
            depth_groups[depth] = level_nodes
        frontier = next_frontier
        if not frontier:
            break

    direct_count = len(depth_groups.get(1, []))
    total_affected = sum(len(nodes) for nodes in depth_groups.values())
    process_count = len(affected_processes)

    if direct_count >= RISK_CRITICAL_DEPENDENTS or process_count >= RISK_CRITICAL_PROCESSES:
        risk = "CRITICAL"
    elif direct_count >= RISK_HIGH_DEPENDENTS or process_count >= RISK_HIGH_PROCESSES:
        risk = "HIGH"
    elif direct_count >= RISK_MEDIUM_DEPENDENTS:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "target": node_to_dict(root),
        "risk": risk,
        "direct_count": direct_count,
        "total_affected": total_affected,
        "depth_groups": {str(k): v for k, v in depth_groups.items()},
        "affected_processes": affected_processes,
    }
