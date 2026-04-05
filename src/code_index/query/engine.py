"""Unified query engine — facade that delegates to focused query modules."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from code_index import config
from code_index.config import EdgeType, NodeLabel
from code_index.embeddings.engine import EmbeddingEngine
from code_index.graph.models import KnowledgeGraph
from code_index.query.changes import detect_changes as _detect_changes
from code_index.query.fulltext import search_fulltext
from code_index.query.helpers import (
    collect_process_participation,
    node_to_dict,
    resolve_node,
)
from code_index.query.hybrid import merge_with_rrf
from code_index.query.impact import analyse_impact
from code_index.query.rename import plan_rename
from code_index.query.semantic import search_semantic
from code_index.storage.db import IndexDatabase

logger = logging.getLogger(__name__)


class QueryEngine:
    """High-level query facade that orchestrates BM25, semantic, and graph lookups."""

    def __init__(
        self, db: IndexDatabase, embeddings: EmbeddingEngine | None
    ) -> None:
        self.db = db
        self.embeddings = embeddings
        self._graph: KnowledgeGraph | None = None

    def _get_graph(self) -> KnowledgeGraph:
        """Lazy-load the in-memory graph for fast BFS operations."""
        if self._graph is None:
            self._graph = self.db.load_graph_to_memory()
        return self._graph

    # ── Main search ────────────────────────────────────────────────

    def query(
        self,
        query_text: str,
        task_context: str | None = None,
        goal: str | None = None,
        limit: int = 10,
        max_symbols: int = 50,
        include_content: bool = False,
    ) -> dict:
        """Hybrid search combining BM25 and semantic results via RRF."""
        enriched_query = query_text
        if task_context:
            enriched_query = f"{task_context} {enriched_query}"
        if goal:
            enriched_query = f"{goal} {enriched_query}"

        bm25_results: list[dict] = []
        semantic_results: list[dict] = []

        def _bm25() -> None:
            nonlocal bm25_results
            bm25_results = search_fulltext(self.db, enriched_query, limit=max_symbols)

        def _semantic() -> None:
            nonlocal semantic_results
            if self.embeddings is not None:
                semantic_results = search_semantic(
                    self.embeddings, self.db, enriched_query, k=max_symbols
                )

        with ThreadPoolExecutor(max_workers=2) as pool:
            pool.submit(_bm25)
            pool.submit(_semantic)
            pool.shutdown(wait=True)

        merged = merge_with_rrf(bm25_results, semantic_results, limit=max_symbols)

        # Enrich each hit with full node data and process participation.
        symbols: list[dict] = []
        process_map: dict[str, dict] = {}

        for hit in merged[:max_symbols]:
            node = self.db.get_node_by_id(hit["node_id"])
            if node is None:
                continue
            symbol = node_to_dict(node, include_content=include_content)
            symbol["rrf_score"] = hit.get("rrf_score", 0.0)

            procs = collect_process_participation(self.db, node.id)
            symbol["processes"] = procs

            for proc in procs:
                pid = proc["process_id"]
                if pid not in process_map:
                    process_map[pid] = {
                        "process_id": pid,
                        "process_name": proc["process_name"],
                        "process_type": proc.get("process_type"),
                        "step_count": None,
                        "matched_symbols": [],
                    }
                process_map[pid]["matched_symbols"].append(node.name)

            symbols.append(symbol)

        processes = sorted(
            process_map.values(),
            key=lambda p: len(p["matched_symbols"]),
            reverse=True,
        )

        return {"processes": processes[:limit], "symbols": symbols[:limit]}

    # ── Symbol context ─────────────────────────────────────────────

    def context(
        self,
        name: str | None = None,
        uid: str | None = None,
        file_path: str | None = None,
        include_content: bool = False,
    ) -> dict:
        """Find a symbol and return its full graph context."""
        node = resolve_node(self.db, name=name, uid=uid, file_path=file_path)
        if node is None:
            return {"symbol": None, "incoming": {}, "outgoing": {}, "processes": []}

        symbol = node_to_dict(node, include_content=include_content)

        outgoing: dict[str, list[dict]] = defaultdict(list)
        for edge in self.db.get_edges_from(node.id):
            target = self.db.get_node_by_id(edge.target_id)
            if target is None:
                continue
            outgoing[edge.type].append({
                "node_id": target.id,
                "name": target.name,
                "label": target.label,
                "file_path": target.file_path,
                "confidence": edge.confidence,
                "step": edge.step,
            })

        incoming: dict[str, list[dict]] = defaultdict(list)
        for edge in self.db.get_edges_to(node.id):
            source = self.db.get_node_by_id(edge.source_id)
            if source is None:
                continue
            incoming[edge.type].append({
                "node_id": source.id,
                "name": source.name,
                "label": source.label,
                "file_path": source.file_path,
                "confidence": edge.confidence,
                "step": edge.step,
            })

        processes = collect_process_participation(self.db, node.id)

        return {
            "symbol": symbol,
            "incoming": dict(incoming),
            "outgoing": dict(outgoing),
            "processes": processes,
        }

    # ── Delegated methods ──────────────────────────────────────────

    def impact(
        self,
        target: str,
        direction: str = "upstream",
        max_depth: int = 5,
        include_tests: bool = False,
        min_confidence: float = 0.5,
    ) -> dict:
        """BFS impact analysis — delegates to query.impact module."""
        return analyse_impact(
            self.db, self._get_graph(), target,
            direction=direction, max_depth=max_depth,
            include_tests=include_tests, min_confidence=min_confidence,
        )

    def detect_changes(
        self,
        scope: str = "HEAD~1..HEAD",
        base_ref: str | None = None,
        repo_path: str | None = None,
    ) -> dict:
        """Map git diff to affected symbols — delegates to query.changes module."""
        return _detect_changes(self.db, scope=scope, base_ref=base_ref, repo_path=repo_path)

    def rename(
        self,
        symbol_name: str,
        new_name: str,
        file_path: str | None = None,
        dry_run: bool = True,
    ) -> dict:
        """Plan a rename — delegates to query.rename module."""
        return plan_rename(
            self.db, symbol_name, new_name,
            file_path=file_path, dry_run=dry_run,
        )

    # ── Repository info ────────────────────────────────────────────

    def list_repos(self) -> list[dict]:
        """Read the global registry JSON and return the list of indexed repos."""
        registry = config.REGISTRY_PATH
        if not registry.exists():
            return []
        try:
            data = json.loads(registry.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
            if isinstance(data, dict) and "repos" in data:
                return data["repos"]
            if isinstance(data, dict):
                # Registry is a flat dict keyed by repo name
                return [{"name": k, **v} for k, v in data.items()]
            return []
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to read registry: %s", exc)
            return []

    def get_repo_context(self, repo_name: str | None = None) -> dict:
        """Return high-level context about the current (or named) repo."""
        meta: dict[str, str | None] = {}
        for key in ("repo_name", "repo_root", "language", "indexed_at"):
            meta[key] = self.db.get_meta(key)

        if repo_name and meta.get("repo_name") != repo_name:
            return {"error": f"Loaded repo is '{meta.get('repo_name')}', not '{repo_name}'"}

        assert self.db.conn is not None
        node_count = self.db.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        edge_count = self.db.conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]

        label_counts: dict[str, int] = {}
        for row in self.db.conn.execute(
            "SELECT label, COUNT(*) as cnt FROM nodes GROUP BY label"
        ).fetchall():
            label_counts[row["label"]] = row["cnt"]

        edge_type_counts: dict[str, int] = {}
        for row in self.db.conn.execute(
            "SELECT type, COUNT(*) as cnt FROM edges GROUP BY type"
        ).fetchall():
            edge_type_counts[row["type"]] = row["cnt"]

        return {
            "meta": meta,
            "node_count": node_count,
            "edge_count": edge_count,
            "label_counts": label_counts,
            "edge_type_counts": edge_type_counts,
        }

    def get_clusters(self, repo_name: str | None = None) -> list[dict]:
        """Return all Community nodes with their member symbols."""
        community_nodes = self.db.get_nodes_by_label(NodeLabel.COMMUNITY)
        clusters: list[dict] = []

        for comm in community_nodes:
            members = self._collect_cluster_members(comm.id)
            clusters.append({
                "cluster_id": comm.id,
                "name": comm.name,
                "description": comm.description,
                "cohesion": comm.cohesion,
                "symbol_count": comm.symbol_count,
                "keywords": comm.keywords,
                "members": members,
            })

        return clusters

    def get_processes(self, repo_name: str | None = None) -> list[dict]:
        """Return all Process nodes with summary info."""
        return [
            {
                "process_id": proc.id,
                "process_name": proc.name,
                "process_type": proc.process_type,
                "description": proc.description,
                "step_count": proc.step_count,
                "entry_point_id": proc.entry_point_id,
                "terminal_id": proc.terminal_id,
            }
            for proc in self.db.get_nodes_by_label(NodeLabel.PROCESS)
        ]

    def get_process_detail(
        self,
        repo_name: str | None = None,
        process_name: str | None = None,
    ) -> dict:
        """Return detailed info about a specific process including its steps."""
        if process_name is None:
            return {"error": "process_name is required"}

        proc = next(
            (p for p in self.db.get_nodes_by_label(NodeLabel.PROCESS) if p.name == process_name),
            None,
        )
        if proc is None:
            return {"error": f"Process '{process_name}' not found"}

        steps = self._collect_process_steps(proc.id)

        entry_point = self._node_summary(proc.entry_point_id)
        terminal = self._node_summary(proc.terminal_id)

        return {
            "process_id": proc.id,
            "process_name": proc.name,
            "process_type": proc.process_type,
            "description": proc.description,
            "step_count": proc.step_count,
            "entry_point": entry_point,
            "terminal": terminal,
            "steps": steps,
        }

    # ── Private helpers ────────────────────────────────────────────

    def _collect_cluster_members(self, community_id: str) -> list[dict]:
        """Collect member symbols for a community node."""
        members: list[dict] = []
        seen: set[str] = set()

        for edge in self.db.get_edges_from(community_id, edge_type=EdgeType.CONTAINS):
            member = self.db.get_node_by_id(edge.target_id)
            if member is not None and member.id not in seen:
                seen.add(member.id)
                members.append({
                    "node_id": member.id,
                    "name": member.name,
                    "label": member.label,
                    "file_path": member.file_path,
                })

        for edge in self.db.get_edges_to(community_id, edge_type=EdgeType.MEMBER_OF):
            member = self.db.get_node_by_id(edge.source_id)
            if member is not None and member.id not in seen:
                seen.add(member.id)
                members.append({
                    "node_id": member.id,
                    "name": member.name,
                    "label": member.label,
                    "file_path": member.file_path,
                })

        return members

    def _collect_process_steps(self, process_id: str) -> list[dict]:
        """Collect ordered steps for a process."""
        steps: list[dict] = []
        seen: set[str] = set()

        for edge in self.db.get_edges_from(process_id, edge_type=EdgeType.STEP_IN_PROCESS):
            step_node = self.db.get_node_by_id(edge.target_id)
            if step_node is not None and step_node.id not in seen:
                seen.add(step_node.id)
                steps.append({
                    "step": edge.step,
                    "node_id": step_node.id,
                    "name": step_node.name,
                    "label": step_node.label,
                    "file_path": step_node.file_path,
                    "signature": step_node.signature,
                })

        for edge in self.db.get_edges_to(process_id, edge_type=EdgeType.STEP_IN_PROCESS):
            step_node = self.db.get_node_by_id(edge.source_id)
            if step_node is not None and step_node.id not in seen:
                seen.add(step_node.id)
                steps.append({
                    "step": edge.step,
                    "node_id": step_node.id,
                    "name": step_node.name,
                    "label": step_node.label,
                    "file_path": step_node.file_path,
                    "signature": step_node.signature,
                })

        steps.sort(key=lambda s: s["step"] if s["step"] is not None else 0)
        return steps

    def _node_summary(self, node_id: str | None) -> dict | None:
        """Return a brief dict for a node by ID, or None."""
        if not node_id:
            return None
        node = self.db.get_node_by_id(node_id)
        if node is None:
            return None
        return {
            "node_id": node.id,
            "name": node.name,
            "label": node.label,
            "file_path": node.file_path,
        }
