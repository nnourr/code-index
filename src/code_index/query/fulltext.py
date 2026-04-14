"""Full-text (BM25) search via SQLite FTS5."""

from __future__ import annotations

from code_index.storage.db import IndexDatabase


def search_fulltext(db: IndexDatabase, query: str, limit: int = 20) -> list[dict]:
    """BM25 search via SQLite FTS5.

    Returns a list of dicts with keys:
    ``node_id``, ``name``, ``label``, ``file_path``, ``score``.
    """
    fts_hits = db.search_fts(query, limit=limit)

    results: list[dict] = []
    for hit in fts_hits:
        node = db.get_node_by_id(hit["node_id"])
        if node is None:
            continue
        results.append(
            {
                "node_id": node.id,
                "name": node.name,
                "label": node.label,
                "file_path": node.file_path,
                "score": float(hit["rank"]),
            }
        )
    return results
