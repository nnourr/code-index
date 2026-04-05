"""Embedding engine: vectorize code nodes and search via FAISS."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import faiss
import numpy as np

from code_index import config
from code_index.graph.models import Node
from code_index.storage.db import IndexDatabase

logger = logging.getLogger(__name__)


def _node_to_text(node: Node) -> str:
    """Build the text representation of a node for embedding.

    Format: ``{label} {name} in {file_path}\n{signature}\n{docstring}\n{content[:2000]}``
    """
    parts: list[str] = [f"{node.label} {node.name}"]
    if node.file_path:
        parts[0] += f" in {node.file_path}"
    if node.signature:
        parts.append(node.signature)
    if node.docstring:
        parts.append(node.docstring)
    if node.content:
        parts.append(node.content[:2000])
    return "\n".join(parts)


class EmbeddingEngine:
    """Manages sentence-transformer embeddings and a FAISS inner-product index."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self.model: "SentenceTransformer | None" = None  # noqa: F821
        self.index: faiss.IndexFlatIP | None = None
        self.id_map: list[str] = []  # faiss_id -> node_id

    # ── Model management ───────────────────────────────────────────

    def load_model(self) -> None:
        """Lazy-load the sentence-transformers model.

        On first call the model is downloaded from Hugging Face Hub and cached
        locally.  All subsequent loads use the cache and never contact HF Hub.
        """
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model: %s", self.model_name)
        try:
            self.model = SentenceTransformer(
                self.model_name, local_files_only=True
            )
        except OSError:
            logger.info("Model not cached — downloading from Hugging Face Hub")
            self.model = SentenceTransformer(self.model_name)


    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Batch-embed *texts*.

        Returns an ``(N, EMBEDDING_DIM)`` float32 array, L2-normalised so that
        inner-product == cosine similarity.
        """
        if not self.model:
            self.load_model()
        assert self.model is not None
        embeddings: np.ndarray = self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return embeddings.astype(np.float32)

    # ── Index building ─────────────────────────────────────────────

    def build_index(
        self,
        nodes: list[Node],
        db: IndexDatabase,
        on_progress: Callable[[float, str], None] | None = None,
        batch_size: int = 64,
    ) -> None:
        """Embed all embeddable nodes and build a FAISS index.

        Steps:
        1. Filter *nodes* to :pydata:`config.EMBEDDABLE_LABELS`.
        2. Build a text representation per node via :func:`_node_to_text`.
        3. Embed in batches of *batch_size*.
        4. Build a ``faiss.IndexFlatIP`` from the resulting vectors.
        5. Persist the ``faiss_id -> node_id`` mapping in the SQLite
           ``embeddings`` table.
        """
        embeddable = [n for n in nodes if n.label in config.EMBEDDABLE_LABELS]
        if not embeddable:
            logger.warning("No embeddable nodes found – skipping index build.")
            return

        texts = [_node_to_text(n) for n in embeddable]
        total = len(texts)
        logger.info("Embedding %d nodes in batches of %d", total, batch_size)

        all_embeddings: list[np.ndarray] = []
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch = texts[start:end]
            batch_emb = self.embed_texts(batch)
            all_embeddings.append(batch_emb)

            progress = end / total
            if on_progress is not None:
                on_progress(progress, f"Embedded {end}/{total} nodes")
            logger.debug("Embedded batch %d-%d / %d", start, end, total)

        vectors = np.vstack(all_embeddings).astype(np.float32)

        # Build FAISS index (inner-product on normalised vectors == cosine).
        self.index = faiss.IndexFlatIP(config.EMBEDDING_DIM)
        self.index.add(vectors)

        # Build id_map and persist to DB.
        self.id_map = [n.id for n in embeddable]

        assert db.conn is not None
        db.conn.execute("DELETE FROM embeddings;")
        db.conn.executemany(
            "INSERT INTO embeddings (faiss_id, node_id) VALUES (?, ?)",
            [(i, node_id) for i, node_id in enumerate(self.id_map)],
        )
        db.conn.commit()

        logger.info(
            "FAISS index built: %d vectors, dim=%d",
            self.index.ntotal,
            config.EMBEDDING_DIM,
        )

    # ── Search ─────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        k: int = 10,
        max_distance: float = 0.5,
    ) -> list[tuple[str, float]]:
        """Semantic search for *query*.

        Returns a list of ``(node_id, score)`` tuples sorted by descending
        relevance.  Only results with ``score >= max_distance`` (cosine
        similarity threshold) are included.
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        query_vec = self.embed_texts([query])  # (1, dim)
        # Clamp k to the number of indexed vectors.
        k = min(k, self.index.ntotal)
        scores, indices = self.index.search(query_vec, k)

        results: list[tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            if score < max_distance:
                continue
            node_id = self.id_map[int(idx)]
            results.append((node_id, float(score)))

        return results

    # ── Persistence ────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        """Write the FAISS index to *path*."""
        if self.index is None:
            raise ValueError("No FAISS index to save – call build_index first.")
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))
        logger.info("FAISS index saved to %s", path)

    def load(self, path: Path, db: IndexDatabase) -> None:
        """Load a FAISS index from *path* and rebuild ``id_map`` from the DB."""
        self.index = faiss.read_index(str(path))

        assert db.conn is not None
        rows = db.conn.execute(
            "SELECT faiss_id, node_id FROM embeddings ORDER BY faiss_id"
        ).fetchall()
        self.id_map = [row["node_id"] for row in rows]

        logger.info(
            "FAISS index loaded from %s (%d vectors, %d id-map entries)",
            path,
            self.index.ntotal,
            len(self.id_map),
        )
