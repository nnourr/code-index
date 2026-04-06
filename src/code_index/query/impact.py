"""Impact analysis via BFS traversal of the knowledge graph."""

from __future__ import annotations

from code_index.config import (
    EdgeType,
    IMPACT_SKIP_EDGE_TYPES,
    classify_risk,
)
from code_index.graph.models import KnowledgeGraph
from code_index.query.helpers import node_to_dict, resolve_node
from code_index.storage.db import IndexDatabase


_DEPTH_DECAY = 0.9  # confidence multiplier per BFS depth level


def analyse_impact(
    db: IndexDatabase,
    graph: KnowledgeGraph,
    target: str,
    direction: str = "upstream",
    max_depth: int = 5,
    include_tests: bool = False,
    min_confidence: float = 0.5,
) -> dict:
    """BFS impact analysis with depth grouping and edge-weight decay.

    *target* can be a node name or node ID.
    *direction*: ``"upstream"`` follows incoming edges (what depends on target),
    ``"downstream"`` follows outgoing edges (what target depends on).

    Confidence decays by ``0.9`` per depth level, so deeper dependencies
    carry less weight. When a node is reachable via multiple paths,
    confidence accumulates (capped at 1.0).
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

    # Track accumulated confidence per node (multi-path accumulation).
    node_confidence: dict[str, float] = {}
    visited: set[str] = {root.id}
    frontier: list[str] = [root.id]
    depth_groups: dict[int, list[dict]] = {}
    affected_processes: list[dict] = []
    seen_processes: set[str] = set()

    for depth in range(1, max_depth + 1):
        decay = _DEPTH_DECAY ** depth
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
                effective_conf = edge.confidence * decay
                if effective_conf < min_confidence:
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

                # Accumulate confidence across multiple paths (cap at 1.0).
                prev = node_confidence.get(neighbour_id, 0.0)
                node_confidence[neighbour_id] = min(1.0, prev + effective_conf)

                if neighbour_id not in visited:
                    visited.add(neighbour_id)
                    next_frontier.append(neighbour_id)
                    level_nodes.append({
                        "node_id": neighbour.id,
                        "name": neighbour.name,
                        "label": neighbour.label,
                        "file_path": neighbour.file_path,
                        "edge_type": edge.type,
                        "confidence": node_confidence[neighbour_id],
                    })

                    # Collect process participation inline
                    for pe in graph.get_edges_to(neighbour_id):
                        if pe.type == EdgeType.PARTICIPATES_IN and pe.source_id not in seen_processes:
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

    risk = classify_risk(direct_count, process_count)

    return {
        "target": node_to_dict(root),
        "risk": risk,
        "risk_score": float(direct_count + process_count * 8.0),
        "direct_count": direct_count,
        "total_affected": total_affected,
        "depth_groups": {str(k): v for k, v in depth_groups.items()},
        "affected_processes": affected_processes,
    }
