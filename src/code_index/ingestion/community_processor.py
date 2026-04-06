"""Detect functional communities in the knowledge graph via Leiden clustering."""

from __future__ import annotations

import os
import random
import signal
from collections import Counter
from typing import Callable

import networkx as nx

from code_index.config import (
    COMMUNITY_LARGE_THRESHOLD,
    COMMUNITY_TIMEOUT_SECONDS,
    CONFIDENCE_MODERATE,
    CONFIDENCE_WEAK,
    EdgeType,
    NodeLabel,
    STRUCTURAL_EDGE_TYPES,
    SYMBOL_LABELS,
)
from code_index.graph.models import Edge, KnowledgeGraph, Node, make_node_id


class _TimeoutError(Exception):
    """Raised when community detection exceeds the time budget."""


def _alarm_handler(signum: int, frame: object) -> None:  # pragma: no cover
    raise _TimeoutError("Community detection timed out")


def _build_networkx_graph(graph: KnowledgeGraph) -> tuple[nx.Graph, dict[str, Node]]:
    """Build an undirected networkx graph from symbol nodes and structural edges.

    Returns the networkx graph and a mapping of node-id -> Node for members.
    """
    symbol_nodes: dict[str, Node] = {}
    for node in graph.iter_nodes():
        if node.label in SYMBOL_LABELS:
            symbol_nodes[node.id] = node

    large = len(symbol_nodes) > COMMUNITY_LARGE_THRESHOLD

    G = nx.Graph()
    for nid in symbol_nodes:
        G.add_node(nid)

    for edge in graph.iter_edges():
        if edge.type not in STRUCTURAL_EDGE_TYPES:
            continue
        if edge.source_id not in symbol_nodes or edge.target_id not in symbol_nodes:
            continue
        if large and edge.confidence < CONFIDENCE_WEAK:
            continue
        G.add_edge(edge.source_id, edge.target_id)

    # Keep degree-0 nodes in the graph so they can be assigned to communities
    # via connected-component or singleton handling. Only prune truly isolated
    # nodes (degree 0) from the clustering input — degree-1 nodes still carry
    # useful signal about which cluster they attach to.
    if large:
        isolated = [n for n, deg in G.degree() if deg == 0]
        G.remove_nodes_from(isolated)
        # Don't remove from symbol_nodes — we'll assign them later

    return G, symbol_nodes


def _run_community_detection(G: nx.Graph, large: bool) -> list[set[str]]:
    """Run Louvain (preferred) or label propagation (fallback) with a timeout.

    Uses higher resolution (1.2) for large graphs to produce more granular
    communities, and lower resolution (0.6) for small graphs to avoid
    over-splitting.
    """
    if G.number_of_nodes() == 0:
        return []

    communities_list: list[set[str]] = []

    # Set an alarm-based timeout (Unix only; silently skip on Windows).
    old_handler = None
    try:
        old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(COMMUNITY_TIMEOUT_SECONDS)
    except (OSError, AttributeError, ValueError):
        pass  # SIGALRM not available on this platform

    try:
        resolution = 1.2 if large else 0.6
        raw = nx.community.louvain_communities(
            G, resolution=resolution, seed=42,
        )
        communities_list = [set(c) for c in raw]
    except (_TimeoutError, Exception):
        # Fallback to fast label propagation.
        raw = nx.community.label_propagation_communities(G)
        communities_list = [set(c) for c in raw]
    finally:
        # Restore previous alarm handler.
        try:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)
        except (OSError, AttributeError, ValueError):
            pass

    return communities_list


def _compute_cohesion(
    G: nx.Graph, members: set[str], sample_size: int = 50
) -> float:
    """Conductance-based cohesion: lower external leakage = higher cohesion.

    Conductance = external_edges / min(internal_volume, external_volume).
    We return ``1 - conductance`` so higher values = more cohesive.

    For large communities (> *sample_size* members) a random sample is used
    to keep computation tractable.
    """
    if len(members) < 2:
        return 0.0

    if len(members) > sample_size:
        sampled = set(random.sample(sorted(members), sample_size))
    else:
        sampled = members

    internal_vol = 0  # edges with both endpoints in community
    external_vol = 0  # edges with one endpoint outside
    for node in sampled:
        for neighbor in G.neighbors(node):
            if neighbor in members:
                internal_vol += 1
            else:
                external_vol += 1

    if internal_vol == 0 and external_vol == 0:
        return 0.0

    denominator = min(internal_vol, external_vol) if external_vol > 0 else internal_vol
    if denominator == 0:
        return 1.0  # no external edges = perfectly cohesive

    conductance = external_vol / denominator
    return max(0.0, 1.0 - conductance)


def _choose_label(members: set[str], symbol_nodes: dict[str, Node], index: int) -> str:
    """Pick a human-readable label for a community.

    Strategy (in priority order):
    1. Most common folder name among member file paths.
    2. Longest common path prefix among member file paths.
    3. ``Cluster_<index>``.
    """
    folders: list[str] = []
    paths: list[str] = []
    for nid in members:
        node = symbol_nodes.get(nid)
        if node and node.file_path:
            paths.append(node.file_path)
            folder = os.path.basename(os.path.dirname(node.file_path))
            if folder:
                folders.append(folder)

    # Strategy 1 -- most common folder
    if folders:
        most_common, count = Counter(folders).most_common(1)[0]
        if count >= 2 or not paths:
            return most_common

    # Strategy 2 -- common prefix
    if paths:
        prefix = os.path.commonpath(paths)
        basename = os.path.basename(prefix)
        if basename:
            return basename

    # Strategy 3 -- fallback
    return f"Cluster_{index}"


def process_communities(
    graph: KnowledgeGraph,
    on_progress: Callable | None = None,
) -> tuple[list[Node], list[Edge]]:
    """Detect functional communities via Louvain clustering.

    Returns ``(community_nodes, member_of_edges)``.

    Algorithm
    ---------
    1. Build an undirected networkx graph from symbol nodes (Function, Class,
       Method, Interface) connected by CALLS / EXTENDS / IMPLEMENTS edges.
       For large graphs (> 5,000 symbols) weak-confidence edges and
       degree-0 nodes are pruned.
    2. Run Louvain community detection (label-propagation fallback)
       with a 45-second timeout. Resolution: 1.2 for large, 0.6 for small.
    3. Create a ``Community`` node per non-singleton cluster and ``MEMBER_OF``
       edges from each symbol to its community. Cohesion measured via
       conductance (1 - external/min(internal, external)).
    """
    G, symbol_nodes = _build_networkx_graph(graph)
    large = len(symbol_nodes) > COMMUNITY_LARGE_THRESHOLD

    if on_progress is not None:
        on_progress("community_detection_start")

    communities_list = _run_community_detection(G, large)

    if on_progress is not None:
        on_progress("community_detection_done")

    community_nodes: list[Node] = []
    member_of_edges: list[Edge] = []

    for idx, members in enumerate(communities_list):
        # Skip singletons
        if len(members) < 2:
            continue

        label = _choose_label(members, symbol_nodes, idx)
        node_id = make_node_id(file_path="", name=label, label=NodeLabel.COMMUNITY, start_line=None)

        # Ensure uniqueness when two communities get the same label
        existing_ids = {n.id for n in community_nodes}
        disambiguated_label = label
        counter = 1
        while node_id in existing_ids:
            counter += 1
            disambiguated_label = f"{label}_{counter}"
            node_id = make_node_id(
                file_path="", name=disambiguated_label, label=NodeLabel.COMMUNITY, start_line=None
            )
        label = disambiguated_label

        cohesion = _compute_cohesion(G, members)

        community_node = Node(
            id=node_id,
            name=label,
            label=NodeLabel.COMMUNITY,
            properties={"cohesion": cohesion, "symbol_count": len(members)},
        )
        community_nodes.append(community_node)

        for member_id in members:
            edge = Edge(
                source_id=member_id,
                target_id=node_id,
                type=EdgeType.MEMBER_OF,
                confidence=1.0,
            )
            member_of_edges.append(edge)

    # ------------------------------------------------------------------
    # Assign orphan symbols to nearest community by file path.
    # Symbols not in the NX graph (e.g. isolated nodes) get assigned to
    # the community whose members most frequently share their directory.
    # ------------------------------------------------------------------
    assigned_ids = {e.source_id for e in member_of_edges}
    orphans = [n for nid, n in symbol_nodes.items() if nid not in assigned_ids]

    if orphans and community_nodes:
        # Build dir -> community_id mapping from existing memberships
        dir_to_community: dict[str, Counter] = {}
        for edge in member_of_edges:
            node = symbol_nodes.get(edge.source_id)
            if node and node.file_path:
                d = os.path.dirname(node.file_path)
                if d not in dir_to_community:
                    dir_to_community[d] = Counter()
                dir_to_community[d][edge.target_id] += 1

        for orphan in orphans:
            if not orphan.file_path:
                continue
            d = os.path.dirname(orphan.file_path)
            # Try exact dir match, then parent dir
            for candidate_dir in [d, os.path.dirname(d)]:
                if candidate_dir in dir_to_community:
                    best_community = dir_to_community[candidate_dir].most_common(1)[0][0]
                    member_of_edges.append(
                        Edge(
                            source_id=orphan.id,
                            target_id=best_community,
                            type=EdgeType.MEMBER_OF,
                            confidence=CONFIDENCE_MODERATE,
                            reason="file-proximity",
                        )
                    )
                    # Update the community's symbol count
                    for cn in community_nodes:
                        if cn.id == best_community and cn.symbol_count is not None:
                            cn.symbol_count += 1
                    break

    if on_progress is not None:
        on_progress("communities_created")

    return community_nodes, member_of_edges
