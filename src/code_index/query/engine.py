"""Unified query engine combining full-text, semantic, and graph queries."""

from __future__ import annotations

import json
import logging
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from code_index import config
from code_index.embeddings.engine import EmbeddingEngine
from code_index.graph.models import Node
from code_index.query.fulltext import search_fulltext
from code_index.query.hybrid import merge_with_rrf
from code_index.query.semantic import search_semantic
from code_index.storage.db import IndexDatabase

logger = logging.getLogger(__name__)


def _node_to_dict(node: Node, include_content: bool = False) -> dict:
    """Convert a Node to a serialisable dict."""
    d: dict = {
        "node_id": node.id,
        "name": node.name,
        "label": node.label,
        "file_path": node.file_path,
        "start_line": node.start_line,
        "end_line": node.end_line,
        "language": node.language,
        "is_exported": node.is_exported,
        "signature": node.signature,
        "docstring": node.docstring,
    }
    if include_content:
        d["content"] = node.content
    return d


class QueryEngine:
    """High-level query facade that orchestrates BM25, semantic, and graph lookups."""

    def __init__(
        self, db: IndexDatabase, embeddings: EmbeddingEngine | None
    ) -> None:
        self.db = db
        self.embeddings = embeddings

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
        """Hybrid search combining BM25 and semantic results via RRF.

        1. Run BM25 + semantic search in parallel via threading.
        2. Merge with Reciprocal Rank Fusion.
        3. Find process participation (STEP_IN_PROCESS edges) for each hit.
        4. Group results by process.
        5. Return ``{processes: [...], symbols: [...]}``.
        """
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
        process_map: dict[str, dict] = {}  # process node_id -> process info

        for hit in merged[:max_symbols]:
            node = self.db.get_node_by_id(hit["node_id"])
            if node is None:
                continue
            symbol = _node_to_dict(node, include_content=include_content)
            symbol["rrf_score"] = hit.get("rrf_score", 0.0)

            # Find processes this symbol participates in.
            step_edges = self.db.get_edges_to(node.id, edge_type="STEP_IN_PROCESS")
            symbol_processes: list[dict] = []
            for edge in step_edges:
                process_node = self.db.get_node_by_id(edge.source_id)
                if process_node is None:
                    continue
                proc_info = {
                    "process_id": process_node.id,
                    "process_name": process_node.name,
                    "step": edge.step,
                }
                symbol_processes.append(proc_info)

                if process_node.id not in process_map:
                    process_map[process_node.id] = {
                        "process_id": process_node.id,
                        "process_name": process_node.name,
                        "process_type": process_node.process_type,
                        "step_count": process_node.step_count,
                        "matched_symbols": [],
                    }
                process_map[process_node.id]["matched_symbols"].append(node.name)

            # Also check outgoing STEP_IN_PROCESS edges.
            step_edges_out = self.db.get_edges_from(node.id, edge_type="STEP_IN_PROCESS")
            for edge in step_edges_out:
                process_node = self.db.get_node_by_id(edge.target_id)
                if process_node is None:
                    continue
                proc_info = {
                    "process_id": process_node.id,
                    "process_name": process_node.name,
                    "step": edge.step,
                }
                symbol_processes.append(proc_info)

                if process_node.id not in process_map:
                    process_map[process_node.id] = {
                        "process_id": process_node.id,
                        "process_name": process_node.name,
                        "process_type": process_node.process_type,
                        "step_count": process_node.step_count,
                        "matched_symbols": [],
                    }
                process_map[process_node.id]["matched_symbols"].append(node.name)

            symbol["processes"] = symbol_processes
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
        """Find a symbol and return its full graph context.

        Returns ``{symbol, incoming, outgoing, processes}`` where incoming
        and outgoing are dicts keyed by edge type.
        """
        node = self._resolve_node(name=name, uid=uid, file_path=file_path)
        if node is None:
            return {"symbol": None, "incoming": {}, "outgoing": {}, "processes": []}

        symbol = _node_to_dict(node, include_content=include_content)

        # Collect outgoing edges grouped by type.
        outgoing: dict[str, list[dict]] = defaultdict(list)
        for edge in self.db.get_edges_from(node.id):
            target = self.db.get_node_by_id(edge.target_id)
            if target is None:
                continue
            outgoing[edge.type].append(
                {
                    "node_id": target.id,
                    "name": target.name,
                    "label": target.label,
                    "file_path": target.file_path,
                    "confidence": edge.confidence,
                    "step": edge.step,
                }
            )

        # Collect incoming edges grouped by type.
        incoming: dict[str, list[dict]] = defaultdict(list)
        for edge in self.db.get_edges_to(node.id):
            source = self.db.get_node_by_id(edge.source_id)
            if source is None:
                continue
            incoming[edge.type].append(
                {
                    "node_id": source.id,
                    "name": source.name,
                    "label": source.label,
                    "file_path": source.file_path,
                    "confidence": edge.confidence,
                    "step": edge.step,
                }
            )

        # Process participation.
        processes: list[dict] = []
        step_edges = self.db.get_edges_to(node.id, edge_type="STEP_IN_PROCESS")
        for edge in step_edges:
            proc = self.db.get_node_by_id(edge.source_id)
            if proc is not None:
                processes.append(
                    {
                        "process_id": proc.id,
                        "process_name": proc.name,
                        "process_type": proc.process_type,
                        "step": edge.step,
                    }
                )
        # Also check outgoing STEP_IN_PROCESS edges.
        step_edges_out = self.db.get_edges_from(node.id, edge_type="STEP_IN_PROCESS")
        for edge in step_edges_out:
            proc = self.db.get_node_by_id(edge.target_id)
            if proc is not None:
                processes.append(
                    {
                        "process_id": proc.id,
                        "process_name": proc.name,
                        "process_type": proc.process_type,
                        "step": edge.step,
                    }
                )

        return {
            "symbol": symbol,
            "incoming": dict(incoming),
            "outgoing": dict(outgoing),
            "processes": processes,
        }

    # ── Impact analysis ────────────────────────────────────────────

    def impact(
        self,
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

        Risk levels:
        - CRITICAL: >= 30 direct dependents OR >= 5 affected processes
        - HIGH: >= 15 direct dependents OR >= 3 affected processes
        - MEDIUM: >= 5 direct dependents
        - LOW: otherwise
        """
        root = self._resolve_node(name=target, uid=target)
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

        for depth in range(1, max_depth + 1):
            next_frontier: list[str] = []
            level_nodes: list[dict] = []

            for node_id in frontier:
                if direction == "upstream":
                    edges = self.db.get_edges_to(node_id)
                else:
                    edges = self.db.get_edges_from(node_id)

                for edge in edges:
                    neighbour_id = (
                        edge.source_id if direction == "upstream" else edge.target_id
                    )
                    if neighbour_id in visited:
                        continue
                    if edge.confidence < min_confidence:
                        continue

                    neighbour = self.db.get_node_by_id(neighbour_id)
                    if neighbour is None:
                        continue

                    # Skip test files unless requested.
                    if not include_tests and neighbour.file_path:
                        fp_lower = neighbour.file_path.lower()
                        if "test" in fp_lower or "spec" in fp_lower:
                            continue

                    visited.add(neighbour_id)
                    next_frontier.append(neighbour_id)
                    level_nodes.append(
                        {
                            "node_id": neighbour.id,
                            "name": neighbour.name,
                            "label": neighbour.label,
                            "file_path": neighbour.file_path,
                            "edge_type": edge.type,
                            "confidence": edge.confidence,
                        }
                    )

            if level_nodes:
                depth_groups[depth] = level_nodes
            frontier = next_frontier
            if not frontier:
                break

        # Count direct dependents (depth 1).
        direct_count = len(depth_groups.get(1, []))
        total_affected = sum(len(nodes) for nodes in depth_groups.values())

        # Find affected processes.
        affected_processes: list[dict] = []
        seen_processes: set[str] = set()
        for node_id in visited:
            if node_id == root.id:
                continue
            for edge in self.db.get_edges_to(node_id, edge_type="STEP_IN_PROCESS"):
                if edge.source_id not in seen_processes:
                    proc = self.db.get_node_by_id(edge.source_id)
                    if proc is not None:
                        seen_processes.add(proc.id)
                        affected_processes.append(
                            {
                                "process_id": proc.id,
                                "process_name": proc.name,
                                "process_type": proc.process_type,
                            }
                        )
            for edge in self.db.get_edges_from(node_id, edge_type="STEP_IN_PROCESS"):
                if edge.target_id not in seen_processes:
                    proc = self.db.get_node_by_id(edge.target_id)
                    if proc is not None:
                        seen_processes.add(proc.id)
                        affected_processes.append(
                            {
                                "process_id": proc.id,
                                "process_name": proc.name,
                                "process_type": proc.process_type,
                            }
                        )

        process_count = len(affected_processes)

        # Determine risk level.
        if direct_count >= 30 or process_count >= 5:
            risk = "CRITICAL"
        elif direct_count >= 15 or process_count >= 3:
            risk = "HIGH"
        elif direct_count >= 5:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        return {
            "target": _node_to_dict(root),
            "risk": risk,
            "direct_count": direct_count,
            "total_affected": total_affected,
            "depth_groups": {str(k): v for k, v in depth_groups.items()},
            "affected_processes": affected_processes,
        }

    # ── Change detection ───────────────────────────────────────────

    def detect_changes(
        self,
        scope: str = "HEAD~1..HEAD",
        base_ref: str | None = None,
        repo_path: str | None = None,
    ) -> dict:
        """Detect affected symbols and processes from a git diff.

        Runs ``git diff`` to get file + line hunks, then finds overlapping
        nodes in the graph and the processes they participate in.
        """
        diff_range = base_ref if base_ref else scope
        cmd = ["git", "diff", "--unified=0", "--no-color", diff_range]
        cwd = repo_path or "."

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd=cwd,
                timeout=30,
            )
            diff_output = result.stdout
        except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
            logger.warning("git diff failed: %s", exc)
            return {
                "error": str(exc),
                "hunks": [],
                "affected_symbols": [],
                "affected_processes": [],
            }

        # Parse hunks: extract file paths and changed line ranges.
        hunks: list[dict] = []
        current_file: str | None = None

        for line in diff_output.splitlines():
            if line.startswith("+++ b/"):
                current_file = line[6:]
            elif line.startswith("@@ ") and current_file:
                # Parse @@ -old,count +new,count @@
                parts = line.split()
                if len(parts) >= 3:
                    new_range = parts[2]  # +start or +start,count
                    if new_range.startswith("+"):
                        new_range = new_range[1:]
                    if "," in new_range:
                        start_str, count_str = new_range.split(",", 1)
                        start = int(start_str)
                        count = int(count_str)
                    else:
                        start = int(new_range)
                        count = 1
                    end = start + max(count - 1, 0)
                    hunks.append(
                        {
                            "file_path": current_file,
                            "start_line": start,
                            "end_line": end,
                        }
                    )

        # Find overlapping nodes for each hunk.
        affected_symbols: list[dict] = []
        seen_node_ids: set[str] = set()
        affected_files: set[str] = set()

        for hunk in hunks:
            affected_files.add(hunk["file_path"])
            nodes_in_file = self.db.get_nodes_by_file(hunk["file_path"])
            for node in nodes_in_file:
                if node.id in seen_node_ids:
                    continue
                if node.start_line is None or node.end_line is None:
                    continue
                # Check overlap: hunk [h_start, h_end] vs node [n_start, n_end].
                if (
                    node.start_line <= hunk["end_line"]
                    and node.end_line >= hunk["start_line"]
                ):
                    seen_node_ids.add(node.id)
                    affected_symbols.append(
                        {
                            "node_id": node.id,
                            "name": node.name,
                            "label": node.label,
                            "file_path": node.file_path,
                            "start_line": node.start_line,
                            "end_line": node.end_line,
                        }
                    )

        # Find affected processes.
        affected_processes: list[dict] = []
        seen_processes: set[str] = set()
        for sym in affected_symbols:
            node_id = sym["node_id"]
            for edge in self.db.get_edges_to(node_id, edge_type="STEP_IN_PROCESS"):
                proc = self.db.get_node_by_id(edge.source_id)
                if proc and proc.id not in seen_processes:
                    seen_processes.add(proc.id)
                    affected_processes.append(
                        {
                            "process_id": proc.id,
                            "process_name": proc.name,
                            "process_type": proc.process_type,
                        }
                    )
            for edge in self.db.get_edges_from(node_id, edge_type="STEP_IN_PROCESS"):
                proc = self.db.get_node_by_id(edge.target_id)
                if proc and proc.id not in seen_processes:
                    seen_processes.add(proc.id)
                    affected_processes.append(
                        {
                            "process_id": proc.id,
                            "process_name": proc.name,
                            "process_type": proc.process_type,
                        }
                    )

        return {
            "scope": diff_range,
            "affected_files": sorted(affected_files),
            "hunks": hunks,
            "affected_symbols": affected_symbols,
            "affected_processes": affected_processes,
        }

    # ── Rename analysis ────────────────────────────────────────────

    def rename(
        self,
        symbol_name: str,
        new_name: str,
        file_path: str | None = None,
        dry_run: bool = True,
    ) -> dict:
        """Analyse graph references and text occurrences for a rename.

        Uses CALLS and IMPORTS edges from the graph, plus a text grep of the
        repo for additional occurrences. Returns an edit list with confidence.
        """
        node = self._resolve_node(name=symbol_name, file_path=file_path)
        if node is None:
            return {"symbol": symbol_name, "edits": [], "error": "Symbol not found"}

        edits: list[dict] = []
        seen_locations: set[str] = set()

        # Add the definition itself.
        if node.file_path and node.start_line:
            edits.append(
                {
                    "file_path": node.file_path,
                    "line": node.start_line,
                    "old_text": symbol_name,
                    "new_text": new_name,
                    "kind": "definition",
                    "confidence": 1.0,
                }
            )
            seen_locations.add(f"{node.file_path}:{node.start_line}")

        # Find references via CALLS edges (incoming calls to this symbol).
        for edge in self.db.get_edges_to(node.id, edge_type="CALLS"):
            caller = self.db.get_node_by_id(edge.source_id)
            if caller and caller.file_path and caller.start_line:
                key = f"{caller.file_path}:{caller.start_line}"
                if key not in seen_locations:
                    seen_locations.add(key)
                    edits.append(
                        {
                            "file_path": caller.file_path,
                            "line": caller.start_line,
                            "old_text": symbol_name,
                            "new_text": new_name,
                            "kind": "call_site",
                            "confidence": edge.confidence,
                        }
                    )

        # Find references via IMPORTS edges (incoming).
        for edge in self.db.get_edges_to(node.id, edge_type="IMPORTS"):
            importer = self.db.get_node_by_id(edge.source_id)
            if importer and importer.file_path and importer.start_line:
                key = f"{importer.file_path}:{importer.start_line}"
                if key not in seen_locations:
                    seen_locations.add(key)
                    edits.append(
                        {
                            "file_path": importer.file_path,
                            "line": importer.start_line,
                            "old_text": symbol_name,
                            "new_text": new_name,
                            "kind": "import",
                            "confidence": edge.confidence,
                        }
                    )

        # Check outgoing IMPORTS from this node.
        for edge in self.db.get_edges_from(node.id, edge_type="IMPORTS"):
            imported = self.db.get_node_by_id(edge.target_id)
            if imported and imported.file_path and imported.start_line:
                key = f"{imported.file_path}:{imported.start_line}"
                if key not in seen_locations:
                    seen_locations.add(key)
                    edits.append(
                        {
                            "file_path": imported.file_path,
                            "line": imported.start_line,
                            "old_text": symbol_name,
                            "new_text": new_name,
                            "kind": "import_target",
                            "confidence": edge.confidence,
                        }
                    )

        # Text grep for additional occurrences not captured by the graph.
        repo_root = self.db.get_meta("repo_root")
        if repo_root:
            try:
                result = subprocess.run(
                    [
                        "grep",
                        "-rn",
                        "--include=*.py",
                        "--include=*.ts",
                        "--include=*.tsx",
                        "--include=*.js",
                        "--include=*.jsx",
                        symbol_name,
                        repo_root,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                for grep_line in result.stdout.splitlines():
                    parts = grep_line.split(":", 2)
                    if len(parts) >= 2:
                        gfile = parts[0]
                        try:
                            gline = int(parts[1])
                        except ValueError:
                            continue
                        key = f"{gfile}:{gline}"
                        if key not in seen_locations:
                            seen_locations.add(key)
                            edits.append(
                                {
                                    "file_path": gfile,
                                    "line": gline,
                                    "old_text": symbol_name,
                                    "new_text": new_name,
                                    "kind": "text_match",
                                    "confidence": 0.6,
                                }
                            )
            except (subprocess.TimeoutExpired, FileNotFoundError):
                pass

        return {
            "symbol": _node_to_dict(node),
            "new_name": new_name,
            "dry_run": dry_run,
            "edit_count": len(edits),
            "edits": edits,
        }

    # ── Repository listing ─────────────────────────────────────────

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
            return []
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to read registry: %s", exc)
            return []

    # ── Repository context ─────────────────────────────────────────

    def get_repo_context(self, repo_name: str | None = None) -> dict:
        """Return high-level context about the current (or named) repo.

        Reads repo metadata from the database and computes basic statistics.
        """
        meta: dict[str, str | None] = {}
        for key in ("repo_name", "repo_root", "language", "indexed_at"):
            meta[key] = self.db.get_meta(key)

        if repo_name and meta.get("repo_name") != repo_name:
            return {
                "error": f"Loaded repo is '{meta.get('repo_name')}', not '{repo_name}'"
            }

        # Compute stats.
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

    # ── Clusters ───────────────────────────────────────────────────

    def get_clusters(self, repo_name: str | None = None) -> list[dict]:
        """Return all Community nodes (clusters) with their member symbols."""
        community_nodes = self.db.get_nodes_by_label("Community")
        clusters: list[dict] = []

        for comm in community_nodes:
            members: list[dict] = []
            for edge in self.db.get_edges_from(comm.id, edge_type="CONTAINS"):
                member = self.db.get_node_by_id(edge.target_id)
                if member is not None:
                    members.append(
                        {
                            "node_id": member.id,
                            "name": member.name,
                            "label": member.label,
                            "file_path": member.file_path,
                        }
                    )
            # Also check MEMBER_OF edges pointing to this community.
            for edge in self.db.get_edges_to(comm.id, edge_type="MEMBER_OF"):
                member = self.db.get_node_by_id(edge.source_id)
                if member is not None:
                    members.append(
                        {
                            "node_id": member.id,
                            "name": member.name,
                            "label": member.label,
                            "file_path": member.file_path,
                        }
                    )

            clusters.append(
                {
                    "cluster_id": comm.id,
                    "name": comm.name,
                    "description": comm.description,
                    "cohesion": comm.cohesion,
                    "symbol_count": comm.symbol_count,
                    "keywords": comm.keywords,
                    "members": members,
                }
            )

        return clusters

    # ── Processes ──────────────────────────────────────────────────

    def get_processes(self, repo_name: str | None = None) -> list[dict]:
        """Return all Process nodes with summary info."""
        process_nodes = self.db.get_nodes_by_label("Process")
        processes: list[dict] = []

        for proc in process_nodes:
            processes.append(
                {
                    "process_id": proc.id,
                    "process_name": proc.name,
                    "process_type": proc.process_type,
                    "description": proc.description,
                    "step_count": proc.step_count,
                    "entry_point_id": proc.entry_point_id,
                    "terminal_id": proc.terminal_id,
                }
            )

        return processes

    def get_process_detail(
        self,
        repo_name: str | None = None,
        process_name: str | None = None,
    ) -> dict:
        """Return detailed info about a specific process including its steps."""
        if process_name is None:
            return {"error": "process_name is required"}

        # Find the process node.
        process_nodes = self.db.get_nodes_by_label("Process")
        proc: Node | None = None
        for p in process_nodes:
            if p.name == process_name:
                proc = p
                break

        if proc is None:
            return {"error": f"Process '{process_name}' not found"}

        # Get all steps via STEP_IN_PROCESS edges from this process.
        steps: list[dict] = []
        seen_step_ids: set[str] = set()

        for edge in self.db.get_edges_from(proc.id, edge_type="STEP_IN_PROCESS"):
            step_node = self.db.get_node_by_id(edge.target_id)
            if step_node is not None and step_node.id not in seen_step_ids:
                seen_step_ids.add(step_node.id)
                steps.append(
                    {
                        "step": edge.step,
                        "node_id": step_node.id,
                        "name": step_node.name,
                        "label": step_node.label,
                        "file_path": step_node.file_path,
                        "signature": step_node.signature,
                    }
                )

        # Also check STEP_IN_PROCESS edges pointing to this process.
        for edge in self.db.get_edges_to(proc.id, edge_type="STEP_IN_PROCESS"):
            step_node = self.db.get_node_by_id(edge.source_id)
            if step_node is not None and step_node.id not in seen_step_ids:
                seen_step_ids.add(step_node.id)
                steps.append(
                    {
                        "step": edge.step,
                        "node_id": step_node.id,
                        "name": step_node.name,
                        "label": step_node.label,
                        "file_path": step_node.file_path,
                        "signature": step_node.signature,
                    }
                )

        # Sort steps by step number.
        steps.sort(key=lambda s: s["step"] if s["step"] is not None else 0)

        # Resolve entry point and terminal.
        entry_point = None
        if proc.entry_point_id:
            ep = self.db.get_node_by_id(proc.entry_point_id)
            if ep:
                entry_point = {
                    "node_id": ep.id,
                    "name": ep.name,
                    "label": ep.label,
                    "file_path": ep.file_path,
                }

        terminal = None
        if proc.terminal_id:
            tp = self.db.get_node_by_id(proc.terminal_id)
            if tp:
                terminal = {
                    "node_id": tp.id,
                    "name": tp.name,
                    "label": tp.label,
                    "file_path": tp.file_path,
                }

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

    def _resolve_node(
        self,
        name: str | None = None,
        uid: str | None = None,
        file_path: str | None = None,
    ) -> Node | None:
        """Resolve a node by ID, name, or name + file_path."""
        # Try direct ID lookup first.
        if uid:
            node = self.db.get_node_by_id(uid)
            if node is not None:
                return node

        if name:
            candidates = self.db.get_nodes_by_name(name)
            if not candidates and uid:
                # Also try uid as a name fallback.
                candidates = self.db.get_nodes_by_name(uid)
            if not candidates:
                return None

            if file_path:
                for c in candidates:
                    if c.file_path == file_path:
                        return c

            # Return the first match.
            return candidates[0]

        return None
