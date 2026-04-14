"""Reciprocal Rank Fusion for merging BM25 and semantic search results."""

from __future__ import annotations

from code_index import config


def merge_with_rrf(
    bm25_results: list[dict],
    semantic_results: list[dict],
    k: int = config.RRF_K,
    limit: int = 10,
) -> list[dict]:
    """Reciprocal Rank Fusion.

    For each result at rank *i*: ``score = 1 / (k + i + 1)``.
    Sum scores for the same ``node_id`` across both lists.
    Sort by combined score descending. Truncate to *limit*.
    Preserve all fields from the original dicts.
    """
    scores: dict[str, float] = {}
    originals: dict[str, dict] = {}

    for rank, item in enumerate(bm25_results):
        node_id = item["node_id"]
        scores[node_id] = scores.get(node_id, 0.0) + 1.0 / (k + rank + 1)
        if node_id not in originals:
            originals[node_id] = dict(item)

    for rank, item in enumerate(semantic_results):
        node_id = item["node_id"]
        scores[node_id] = scores.get(node_id, 0.0) + 1.0 / (k + rank + 1)
        if node_id not in originals:
            originals[node_id] = dict(item)

    sorted_ids = sorted(scores, key=lambda nid: scores[nid], reverse=True)

    results: list[dict] = []
    for node_id in sorted_ids[:limit]:
        entry = dict(originals[node_id])
        entry["rrf_score"] = scores[node_id]
        results.append(entry)

    return results
