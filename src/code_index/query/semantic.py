"""Vector similarity search via FAISS."""

from __future__ import annotations

from code_index.embeddings.engine import EmbeddingEngine
from code_index.storage.db import IndexDatabase


def search_semantic(
    engine: EmbeddingEngine,
    db: IndexDatabase,
    query: str,
    k: int = 10,
    max_distance: float = 0.5,
) -> list[dict]:
    """Vector similarity search.

    Returns a list of dicts with keys:
    ``node_id``, ``name``, ``label``, ``file_path``, ``score``.
    """
    hits = engine.search(query, k=k, max_distance=max_distance)

    results: list[dict] = []
    for node_id, score in hits:
        node = db.get_node_by_id(node_id)
        if node is None:
            continue
        results.append(
            {
                "node_id": node.id,
                "name": node.name,
                "label": node.label,
                "file_path": node.file_path,
                "score": float(score),
            }
        )
    return results
