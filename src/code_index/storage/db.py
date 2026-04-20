"""SQLite-backed persistent storage for the knowledge graph."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from code_index.graph.models import Edge, KnowledgeGraph, Node

# ── SQL DDL ─────────────────────────────────────────────────────────

_CREATE_NODES = """
CREATE TABLE IF NOT EXISTS nodes (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    label           TEXT NOT NULL,
    file_path       TEXT,
    start_line      INTEGER,
    end_line        INTEGER,
    language        TEXT,
    is_exported     INTEGER NOT NULL DEFAULT 0,
    signature       TEXT,
    docstring       TEXT,
    content         TEXT,
    properties      TEXT           -- JSON object for label-specific metadata
);
"""

_CREATE_EDGES = """
CREATE TABLE IF NOT EXISTS edges (
    source_id   TEXT NOT NULL,
    target_id   TEXT NOT NULL,
    type        TEXT NOT NULL,
    confidence  REAL NOT NULL DEFAULT 1.0,
    reason      TEXT,
    step        INTEGER,
    UNIQUE(source_id, target_id, type)
);
"""

_CREATE_NODES_FTS = """
CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
    name, label, file_path, signature, docstring, content,
    content='nodes',
    content_rowid='rowid'
);
"""

_CREATE_EMBEDDINGS = """
CREATE TABLE IF NOT EXISTS embeddings (
    faiss_id    INTEGER PRIMARY KEY,
    node_id     TEXT NOT NULL
);
"""

_CREATE_REPO_META = """
CREATE TABLE IF NOT EXISTS repo_meta (
    key     TEXT PRIMARY KEY,
    value   TEXT
);
"""

_CREATE_PARSE_CACHE = """
CREATE TABLE IF NOT EXISTS parse_cache (
    file_path       TEXT PRIMARY KEY,
    content_hash    TEXT NOT NULL,
    parse_result    TEXT NOT NULL
);
"""

# Indexes for common query patterns
_CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_nodes_label ON nodes(label);",
    "CREATE INDEX IF NOT EXISTS idx_nodes_file_path ON nodes(file_path);",
    "CREATE INDEX IF NOT EXISTS idx_nodes_name ON nodes(name);",
    "CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);",
    "CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);",
    "CREATE INDEX IF NOT EXISTS idx_edges_type ON edges(type);",
    "CREATE INDEX IF NOT EXISTS idx_embeddings_node ON embeddings(node_id);",
]


def _node_to_row(node: Node) -> tuple:
    props = json.dumps(node.properties) if node.properties else None
    return (
        node.id,
        node.name,
        node.label,
        node.file_path,
        node.start_line,
        node.end_line,
        node.language,
        int(node.is_exported),
        node.signature,
        node.docstring,
        node.content,
        props,
    )


def _row_to_node(row: sqlite3.Row) -> Node:
    props_raw = row["properties"]
    properties = json.loads(props_raw) if props_raw else {}
    return Node(
        id=row["id"],
        name=row["name"],
        label=row["label"],
        file_path=row["file_path"],
        start_line=row["start_line"],
        end_line=row["end_line"],
        language=row["language"],
        is_exported=bool(row["is_exported"]),
        signature=row["signature"],
        docstring=row["docstring"],
        content=row["content"],
        properties=properties,
    )


def _row_to_edge(row: sqlite3.Row) -> Edge:
    return Edge(
        source_id=row["source_id"],
        target_id=row["target_id"],
        type=row["type"],
        confidence=row["confidence"],
        reason=row["reason"],
        step=row["step"],
    )


class IndexDatabase:
    """SQLite storage layer for the code-index knowledge graph."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.conn: sqlite3.Connection | None = None

    # ── Lifecycle ───────────────────────────────────────────────────

    def initialize(self) -> None:
        """Open (or create) the database and ensure all tables exist.

        Uses WAL journal mode for concurrent read performance.
        """
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA foreign_keys=ON;")

        self.conn.executescript(
            _CREATE_NODES
            + _CREATE_EDGES
            + _CREATE_NODES_FTS
            + _CREATE_EMBEDDINGS
            + _CREATE_REPO_META
            + _CREATE_PARSE_CACHE
        )
        for idx_sql in _CREATE_INDEXES:
            self.conn.execute(idx_sql)
        self.conn.commit()

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    # ── Node CRUD ───────────────────────────────────────────────────

    def insert_nodes(self, nodes: list[Node]) -> int:
        """Batch-insert nodes (INSERT OR REPLACE). Returns count inserted."""
        if not nodes:
            return 0
        sql = """
            INSERT OR REPLACE INTO nodes (
                id, name, label, file_path, start_line, end_line, language,
                is_exported, signature, docstring, content, properties
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
        """
        rows = [_node_to_row(n) for n in nodes]
        assert self.conn is not None
        self.conn.executemany(sql, rows)
        self.conn.commit()
        return len(rows)

    def get_node_by_id(self, node_id: str) -> Node | None:
        assert self.conn is not None
        row = self.conn.execute(
            "SELECT * FROM nodes WHERE id = ?", (node_id,)
        ).fetchone()
        return _row_to_node(row) if row else None

    def get_nodes_by_name(self, name: str) -> list[Node]:
        assert self.conn is not None
        rows = self.conn.execute(
            "SELECT * FROM nodes WHERE name = ?", (name,)
        ).fetchall()
        return [_row_to_node(r) for r in rows]

    def get_nodes_by_label(self, label: str) -> list[Node]:
        assert self.conn is not None
        rows = self.conn.execute(
            "SELECT * FROM nodes WHERE label = ?", (label,)
        ).fetchall()
        return [_row_to_node(r) for r in rows]

    def get_nodes_by_file(self, file_path: str) -> list[Node]:
        assert self.conn is not None
        rows = self.conn.execute(
            "SELECT * FROM nodes WHERE file_path = ?", (file_path,)
        ).fetchall()
        return [_row_to_node(r) for r in rows]

    def delete_nodes_by_file(self, file_path: str) -> int:
        """Delete all nodes for *file_path* and return the count removed."""
        assert self.conn is not None
        # Collect IDs first so we can clean up edges.
        ids = [
            r["id"]
            for r in self.conn.execute(
                "SELECT id FROM nodes WHERE file_path = ?", (file_path,)
            ).fetchall()
        ]
        if not ids:
            return 0

        placeholders = ",".join("?" for _ in ids)
        self.conn.execute(
            f"DELETE FROM edges WHERE source_id IN ({placeholders}) OR target_id IN ({placeholders})",
            ids + ids,
        )
        self.conn.execute("DELETE FROM nodes WHERE file_path = ?", (file_path,))
        self.conn.commit()
        return len(ids)

    # ── Edge CRUD ───────────────────────────────────────────────────

    def insert_edges(self, edges: list[Edge]) -> int:
        if not edges:
            return 0
        sql = """
            INSERT OR IGNORE INTO edges (source_id, target_id, type, confidence, reason, step)
            VALUES (?,?,?,?,?,?)
        """
        rows = [
            (e.source_id, e.target_id, e.type, e.confidence, e.reason, e.step)
            for e in edges
        ]
        assert self.conn is not None
        self.conn.executemany(sql, rows)
        self.conn.commit()
        return len(rows)

    def get_edges_from(
        self, source_id: str, edge_type: str | None = None
    ) -> list[Edge]:
        assert self.conn is not None
        if edge_type is None:
            rows = self.conn.execute(
                "SELECT * FROM edges WHERE source_id = ?", (source_id,)
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM edges WHERE source_id = ? AND type = ?",
                (source_id, edge_type),
            ).fetchall()
        return [_row_to_edge(r) for r in rows]

    def get_edges_to(
        self, target_id: str, edge_type: str | None = None
    ) -> list[Edge]:
        assert self.conn is not None
        if edge_type is None:
            rows = self.conn.execute(
                "SELECT * FROM edges WHERE target_id = ?", (target_id,)
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM edges WHERE target_id = ? AND type = ?",
                (target_id, edge_type),
            ).fetchall()
        return [_row_to_edge(r) for r in rows]

    # ── Full-text search ────────────────────────────────────────────

    def rebuild_fts(self) -> None:
        """Rebuild the FTS5 index from the current nodes table.

        Uses the FTS5 'rebuild' command which is the correct way to
        re-synchronise an external-content FTS table.
        """
        assert self.conn is not None
        self.conn.execute("INSERT INTO nodes_fts(nodes_fts) VALUES('rebuild');")
        self.conn.commit()

    @staticmethod
    def _sanitize_fts_query(query: str) -> str:
        """Convert natural language query to FTS5 OR-query of individual terms."""
        import re
        # Strip anything that isn't alphanumeric/underscore/whitespace
        tokens = re.findall(r"\w+", query.lower())
        if not tokens:
            return query
        # Quote each token to avoid FTS5 syntax errors, join with OR
        return " OR ".join(f'"{t}"' for t in tokens)

    def search_fts(self, query: str, limit: int = 20) -> list[dict]:
        """Search the FTS index.

        Returns a list of dicts with keys ``node_id``, ``rank``, and ``snippet``.
        """
        assert self.conn is not None
        fts_query = self._sanitize_fts_query(query)
        rows = self.conn.execute(
            """
            SELECT n.id AS node_id, nodes_fts.rank AS rank,
                   snippet(nodes_fts, 0, '<b>', '</b>', '…', 32) AS snippet
            FROM nodes_fts
            JOIN nodes n ON n.rowid = nodes_fts.rowid
            WHERE nodes_fts MATCH ?
            ORDER BY nodes_fts.rank
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()
        return [
            {"node_id": r["node_id"], "rank": r["rank"], "snippet": r["snippet"]}
            for r in rows
        ]

    # ── Repo metadata ───────────────────────────────────────────────

    def set_meta(self, key: str, value: str) -> None:
        assert self.conn is not None
        self.conn.execute(
            "INSERT OR REPLACE INTO repo_meta (key, value) VALUES (?, ?)",
            (key, value),
        )
        self.conn.commit()

    def get_meta(self, key: str) -> str | None:
        assert self.conn is not None
        row = self.conn.execute(
            "SELECT value FROM repo_meta WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else None

    # ── Parse cache ─────────────────────────────────────────────────

    def get_parse_cache_entries(self) -> dict[str, tuple[str, str]]:
        """Return ``{file_path: (content_hash, parse_result_json)}`` for all cached files."""
        assert self.conn is not None
        rows = self.conn.execute(
            "SELECT file_path, content_hash, parse_result FROM parse_cache"
        ).fetchall()
        return {
            r["file_path"]: (r["content_hash"], r["parse_result"]) for r in rows
        }

    def upsert_parse_cache(self, entries: list[tuple[str, str, str]]) -> None:
        """Batch upsert ``(file_path, content_hash, parse_result_json)``."""
        if not entries:
            return
        assert self.conn is not None
        self.conn.executemany(
            "INSERT OR REPLACE INTO parse_cache (file_path, content_hash, parse_result) "
            "VALUES (?, ?, ?)",
            entries,
        )
        self.conn.commit()

    def prune_parse_cache(self, keep_paths: set[str]) -> None:
        """Remove parse_cache rows for files not in *keep_paths*."""
        assert self.conn is not None
        existing = {
            r["file_path"]
            for r in self.conn.execute(
                "SELECT file_path FROM parse_cache"
            ).fetchall()
        }
        to_delete = existing - keep_paths
        if not to_delete:
            return
        self.conn.executemany(
            "DELETE FROM parse_cache WHERE file_path = ?",
            [(p,) for p in to_delete],
        )
        self.conn.commit()

    def clear_parse_cache(self) -> None:
        """Drop all parse_cache rows (used when the cache format version changes)."""
        assert self.conn is not None
        self.conn.execute("DELETE FROM parse_cache")
        self.conn.commit()

    # ── Bulk graph I/O ──────────────────────────────────────────────

    def load_graph(self, graph: KnowledgeGraph) -> None:
        """Persist an in-memory KnowledgeGraph into the database.

        Clears existing data and replaces it entirely.
        """
        assert self.conn is not None
        self.conn.execute("DELETE FROM edges;")
        self.conn.execute("DELETE FROM nodes;")
        self.conn.commit()

        self.insert_nodes(list(graph.iter_nodes()))
        self.insert_edges(list(graph.iter_edges()))
        self.rebuild_fts()

    def load_graph_to_memory(self) -> KnowledgeGraph:
        """Read the full graph from the database into a KnowledgeGraph."""
        assert self.conn is not None
        graph = KnowledgeGraph()

        for row in self.conn.execute("SELECT * FROM nodes").fetchall():
            graph.add_node(_row_to_node(row))

        for row in self.conn.execute("SELECT * FROM edges").fetchall():
            graph.add_edge(_row_to_edge(row))

        return graph
