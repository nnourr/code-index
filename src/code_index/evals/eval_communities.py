"""Evaluate community detection quality.

A good community should:
1. Have high COHESION — members actually call/import/extend each other
2. Have clear BOUNDARIES — few edges crossing to other communities
3. Be FILE-COHERENT — members mostly live in the same directory
4. Be SIZE-BALANCED — not too big (>500 = probably "misc"), not singletons
5. Be USEFUL FOR SEARCH — when you find one member, the others are relevant
"""

from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from code_index.graph.models import KnowledgeGraph, Node
from code_index.storage.db import IndexDatabase


@dataclass
class CommunityEvalResult:
    """Scores for community detection quality. All scores 0-1 (higher = better)."""

    total_communities: int
    total_symbols: int
    coverage: float  # fraction of symbols assigned to a community

    # Quality scores (0-1)
    cohesion_score: float  # avg internal edge density
    separation_score: float  # avg (1 - external_edges / total_edges)
    file_coherence_score: float  # avg fraction of members sharing top directory
    size_balance_score: float  # penalizes too-big and singleton communities
    name_quality_score: float  # fraction of communities with non-generic names

    # Derived
    overall_score: float = field(init=False)

    # Distribution details
    size_distribution: dict = field(default_factory=dict)
    worst_communities: list = field(default_factory=list)
    best_communities: list = field(default_factory=list)

    def __post_init__(self):
        weights = {
            "cohesion": 0.30,
            "separation": 0.20,
            "file_coherence": 0.20,
            "size_balance": 0.15,
            "name_quality": 0.05,
            "coverage": 0.10,
        }
        self.overall_score = (
            weights["cohesion"] * self.cohesion_score
            + weights["separation"] * self.separation_score
            + weights["file_coherence"] * self.file_coherence_score
            + weights["size_balance"] * self.size_balance_score
            + weights["name_quality"] * self.name_quality_score
            + weights["coverage"] * self.coverage
        )


def eval_communities(db: IndexDatabase) -> CommunityEvalResult:
    """Run community quality evaluation against an indexed repo."""
    graph = db.load_graph_to_memory()

    # Collect communities and their members
    community_nodes = [n for n in graph.iter_nodes() if n.label == "Community"]
    symbol_nodes = [
        n
        for n in graph.iter_nodes()
        if n.label in ("Function", "Class", "Method", "Interface")
    ]

    if not community_nodes or not symbol_nodes:
        return CommunityEvalResult(
            total_communities=0,
            total_symbols=len(symbol_nodes),
            coverage=0.0,
            cohesion_score=0.0,
            separation_score=0.0,
            file_coherence_score=0.0,
            size_balance_score=0.0,
            name_quality_score=0.0,
            size_distribution={},
        )

    # Build community membership: community_id -> [member_node_ids]
    memberships: dict[str, list[str]] = {}
    node_to_community: dict[str, str] = {}

    for edge in graph.iter_edges():
        if edge.type == "MEMBER_OF":
            node_to_community[edge.source_id] = edge.target_id
            memberships.setdefault(edge.target_id, []).append(edge.source_id)

    # --- Coverage ---
    assigned = sum(1 for n in symbol_nodes if n.id in node_to_community)
    coverage = assigned / len(symbol_nodes) if symbol_nodes else 0.0

    # --- Per-community metrics ---
    cohesions: list[float] = []
    separations: list[float] = []
    file_coherences: list[float] = []
    sizes: list[int] = []
    name_qualities: list[float] = []
    community_scores: list[tuple[float, str, int]] = []

    for comm in community_nodes:
        member_ids = set(memberships.get(comm.id, []))
        if len(member_ids) < 2:
            continue

        sizes.append(len(member_ids))

        # COHESION: fraction of possible internal edges that exist
        internal_edges = 0
        external_edges = 0
        total_edges = 0

        for mid in member_ids:
            for edge in graph.get_edges_from(mid):
                if edge.type in ("CALLS", "IMPORTS", "EXTENDS", "IMPLEMENTS"):
                    total_edges += 1
                    if edge.target_id in member_ids:
                        internal_edges += 1
                    else:
                        external_edges += 1

        if total_edges > 0:
            cohesion = internal_edges / total_edges
            separation = 1.0 - (external_edges / total_edges)
        else:
            cohesion = 0.0
            separation = 1.0

        cohesions.append(cohesion)
        separations.append(separation)

        # FILE COHERENCE: do members share a common directory?
        dirs: list[str] = []
        for mid in member_ids:
            node = graph.get_node(mid)
            if node and node.file_path:
                parts = PurePosixPath(node.file_path).parts
                if len(parts) >= 2:
                    dirs.append(parts[0] + "/" + parts[1] if len(parts) > 1 else parts[0])
                elif parts:
                    dirs.append(parts[0])

        if dirs:
            most_common_dir, count = Counter(dirs).most_common(1)[0]
            file_coherence = count / len(dirs)
        else:
            file_coherence = 0.0
        file_coherences.append(file_coherence)

        # NAME QUALITY: is the name generic?
        generic_names = {"Cluster_", "Community_", "unknown", "misc"}
        name_ok = not any(comm.name.startswith(g) for g in generic_names)
        name_qualities.append(1.0 if name_ok else 0.0)

        # Track for best/worst
        score = (cohesion * 0.4 + separation * 0.3 + file_coherence * 0.3)
        community_scores.append((score, comm.name, len(member_ids)))

    # --- Size balance ---
    # Ideal: most communities between 5-200 symbols
    if sizes:
        good_size = sum(1 for s in sizes if 3 <= s <= 500) / len(sizes)
    else:
        good_size = 0.0

    # --- Size distribution ---
    size_buckets = {"1-5": 0, "6-20": 0, "21-50": 0, "51-200": 0, "201-500": 0, "500+": 0}
    for s in sizes:
        if s <= 5:
            size_buckets["1-5"] += 1
        elif s <= 20:
            size_buckets["6-20"] += 1
        elif s <= 50:
            size_buckets["21-50"] += 1
        elif s <= 200:
            size_buckets["51-200"] += 1
        elif s <= 500:
            size_buckets["201-500"] += 1
        else:
            size_buckets["500+"] += 1

    # Sort communities by score
    community_scores.sort(key=lambda x: x[0])
    worst = [{"name": c[1], "size": c[2], "score": round(c[0], 3)} for c in community_scores[:5]]
    best = [{"name": c[1], "size": c[2], "score": round(c[0], 3)} for c in community_scores[-5:]]

    return CommunityEvalResult(
        total_communities=len(community_nodes),
        total_symbols=len(symbol_nodes),
        coverage=coverage,
        cohesion_score=statistics.mean(cohesions) if cohesions else 0.0,
        separation_score=statistics.mean(separations) if separations else 0.0,
        file_coherence_score=statistics.mean(file_coherences) if file_coherences else 0.0,
        size_balance_score=good_size,
        name_quality_score=statistics.mean(name_qualities) if name_qualities else 0.0,
        size_distribution=size_buckets,
        worst_communities=worst,
        best_communities=best,
    )
