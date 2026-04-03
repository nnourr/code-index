"""Unified query interface used by the MCP server."""

from __future__ import annotations

import json
import subprocess
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from code_index import config
from code_index.embeddings.engine import EmbeddingEngine
from code_index.storage.db import IndexDatabase
from code_index.query.fulltext import search_fulltext
from code_index.query.semantic import search_semantic
from code_index.query.hybrid import merge_with_rrf


class QueryEngine:
    """Unified query interface used by MCP server."""

    def __init__(self, db: IndexDatabase, embeddings: EmbeddingEngine | None = None):
        self.db = db
        self.embeddings = embeddings

    # ── query ─────────────────────────────────────────────────────

    def query(
        self,
        query_text: str,
        task_context: str | None = None,
        goal: str | None = None,
        limit: int = 10,
        max_symbols: int = 50,
        include_content: bool = False,
    ) -> dict:
        """Hybrid search grouped by process."""
        full_query = query_text
        if task_context:
            full_query = f"{task_context} {full_query}"
        if goal:
            full_query = f"{full_query} {goal}"

        bm25_results: list[dict] = []
        semantic_results: list[dict] = []

        def _bm25() -> None:
            nonlocal bm25_results
            bm25_results = search_fulltext(self.db, full_query, limit=max_symbols)

        def _semantic() -> None:
            nonlocal semantic_results
            if self.embeddings and self.embeddings.index is not None:
                semantic_results = search_semantic(
                    self.embeddings, self.db, full_query, k=max_symbols
                )

        with ThreadPoolExecutor(max_workers=2) as pool:
            pool.submit(_bm25)
            pool.submit(_semantic)
            pool.shutdown(wait=True)

        merged = merge_with_rrf(bm25_results, semantic_results, limit=max_symbols)

        # Group by process participation
        process_map: dict[str, list[dict]] = {}
        ungrouped: list[dict] = []

        for hit in merged:
            node_id = hit["node_id"]
            edges = self.db.get_edges_to(node_id, edge_type="STEP_IN_PROCESS")
            edges += self.db.get_edges_from(node_id, edge_type="STEP_IN_PROCESS")
            process_ids = set()
            for e in edges:
                other = e.source_id if e.source_id != node_id else e.target_id
                pnode = self.db.get_node_by_id(other)
                if pnode and pnode.label == "Process":
                    process_ids.add(pnode.id)

            if include_content:
                node = self.db.get_node_by_id(node_id)
                if node:
                    hit["content"] = node.content
                    hit["signature"] = node.signature

            if process_ids:
                for pid in process_ids:
                    process_map.setdefault(pid, []).append(hit)
            else:
                ungrouped.append(hit)

        # Build process list with aggregate scores
        processes: list[dict] = []
        for pid, symbols in process_map.items():
            pnode = self.db.get_node_by_id(pid)
            agg_score = sum(s.get("score", 0) for s in symbols)
            processes.append({
                "process_id": pid,
                "name": pnode.name if pnode else pid,
                "process_type": pnode.process_type if pnode else None,
                "step_count": pnode.step_count if pnode else None,
                "aggregate_score": agg_score,
                "symbols": symbols[:limit],
            })

        processes.sort(key=lambda p: p["aggregate_score"], reverse=True)

        return {
            "processes": processes[:limit],
            "symbols": ungrouped[:limit],
            "hint": "Use context(name: '<symbol>') to dive deeper into a specific symbol.",
        }

    # ── context ───────────────────────────────────────────────────

    def context(
        self,
        name: str | None = None,
        uid: str | None = None,
        file_path: str | None = None,
        include_content: bool = False,
    ) -> dict:
        """360-degree symbol view."""
        node = None
        if uid:
            node = self.db.get_node_by_id(uid)
        if node is None and name:
            candidates = self.db.get_nodes_by_name(name)
            if file_path:
                candidates = [n for n in candidates if n.file_path == file_path]
            if candidates:
                node = candidates[0]

        if node is None:
            return {"error": f"Symbol not found: {name or uid}"}

        symbol_info: dict[str, Any] = {
            "id": node.id,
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
            symbol_info["content"] = node.content

        # Incoming edges
        incoming: dict[str, list[dict]] = {}
        for edge in self.db.get_edges_to(node.id):
            src = self.db.get_node_by_id(edge.source_id)
            if src is None:
                continue
            entry = {
                "node_id": src.id,
                "name": src.name,
                "label": src.label,
                "file_path": src.file_path,
                "confidence": edge.confidence,
            }
            incoming.setdefault(edge.type, []).append(entry)

        # Outgoing edges
        outgoing: dict[str, list[dict]] = {}
        for edge in self.db.get_edges_from(node.id):
            tgt = self.db.get_node_by_id(edge.target_id)
            if tgt is None:
                continue
            entry = {
                "node_id": tgt.id,
                "name": tgt.name,
                "label": tgt.label,
                "file_path": tgt.file_path,
                "confidence": edge.confidence,
            }
            outgoing.setdefault(edge.type, []).append(entry)

        # Process participation
        processes: list[dict] = []
        for edge in self.db.get_edges_from(node.id, edge_type="STEP_IN_PROCESS"):
            pnode = self.db.get_node_by_id(edge.target_id)
            if pnode:
                processes.append({
                    "process_id": pnode.id,
                    "name": pnode.name,
                    "step": edge.step,
                })
        for edge in self.db.get_edges_to(node.id, edge_type="STEP_IN_PROCESS"):
            pnode = self.db.get_node_by_id(edge.source_id)
            if pnode and pnode.label == "Process":
                processes.append({
                    "process_id": pnode.id,
                    "name": pnode.name,
                    "step": edge.step,
                })

        return {
            "symbol": symbol_info,
            "incoming": incoming,
            "outgoing": outgoing,
            "processes": processes,
            "hint": "Use impact(target: '{}') to check blast radius.".format(node.name),
        }

    # ── impact ────────────────────────────────────────────────────

    def impact(
        self,
        target: str,
        direction: str = "upstream",
        max_depth: int = 5,
        include_tests: bool = False,
        min_confidence: float = 0.5,
    ) -> dict:
        """BFS impact analysis with depth grouping."""
        # Find target node
        candidates = self.db.get_nodes_by_name(target)
        if not candidates:
            return {"error": f"Symbol not found: {target}"}
        target_node = candidates[0]

        visited: set[str] = {target_node.id}
        frontier: list[str] = [target_node.id]
        by_depth: dict[int, list[dict]] = {}
        affected_processes: set[str] = set()

        for depth in range(1, max_depth + 1):
            next_frontier: list[str] = []
            depth_results: list[dict] = []

            for node_id in frontier:
                if direction == "upstream":
                    edges = self.db.get_edges_to(node_id)
                else:
                    edges = self.db.get_edges_from(node_id)

                for edge in edges:
                    if edge.confidence < min_confidence:
                        continue
                    if edge.type in ("MEMBER_OF", "STEP_IN_PROCESS", "CONTAINS"):
                        continue

                    other_id = edge.source_id if direction == "upstream" else edge.target_id
                    if other_id in visited:
                        continue

                    other_node = self.db.get_node_by_id(other_id)
                    if other_node is None:
                        continue

                    if not include_tests and other_node.file_path and (
                        "test" in other_node.file_path.lower()
                        or "spec" in other_node.file_path.lower()
                    ):
                        continue

                    visited.add(other_id)
                    next_frontier.append(other_id)
                    depth_results.append({
                        "node_id": other_id,
                        "name": other_node.name,
                        "label": other_node.label,
                        "file_path": other_node.file_path,
                        "edge_type": edge.type,
                        "confidence": edge.confidence,
                    })

                    # Check process participation
                    for pe in self.db.get_edges_from(other_id, edge_type="STEP_IN_PROCESS"):
                        pnode = self.db.get_node_by_id(pe.target_id)
                        if pnode and pnode.label == "Process":
                            affected_processes.add(pnode.name)

            if depth_results:
                by_depth[depth] = depth_results
            frontier = next_frontier
            if not frontier:
                break

        # Risk scoring
        direct_count = len(by_depth.get(1, []))
        proc_count = len(affected_processes)
        if direct_count >= 30 or proc_count >= 5:
            risk = "CRITICAL"
        elif direct_count >= 15 or proc_count >= 3:
            risk = "HIGH"
        elif direct_count >= 5:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        total_affected = sum(len(v) for v in by_depth.values())
        summary = (
            f"{total_affected} affected symbols across {len(by_depth)} depth levels, "
            f"{proc_count} processes impacted"
        )

        return {
            "target": {
                "name": target_node.name,
                "label": target_node.label,
                "file_path": target_node.file_path,
            },
            "risk": risk,
            "summary": summary,
            "affected_processes": sorted(affected_processes),
            "byDepth": {
                str(d): {
                    "label": ["", "WILL BREAK", "LIKELY AFFECTED", "MAY NEED TESTING"][min(d, 3)],
                    "symbols": syms,
                }
                for d, syms in by_depth.items()
            },
            "hint": "Use detect_changes() to correlate with recent git changes.",
        }

    # ── detect_changes ────────────────────────────────────────────

    def detect_changes(
        self,
        scope: str = "HEAD~1..HEAD",
        base_ref: str | None = None,
        repo_path: str | None = None,
    ) -> dict:
        """Map git diff to affected symbols and processes."""
        diff_cmd = ["git"]
        if repo_path:
            diff_cmd += ["-C", repo_path]
        diff_cmd += ["diff", "--unified=0"]
        if base_ref:
            diff_cmd.append(f"{base_ref}..HEAD")
        else:
            diff_cmd.append(scope)

        try:
            result = subprocess.run(
                diff_cmd, capture_output=True, text=True, timeout=30
            )
            diff_output = result.stdout
        except Exception:
            return {"error": "Failed to run git diff"}

        # Parse diff hunks
        changed_hunks: list[tuple[str, int, int]] = []
        current_file: str | None = None

        for line in diff_output.splitlines():
            if line.startswith("+++ b/"):
                current_file = line[6:]
            elif line.startswith("@@ ") and current_file:
                match = re.search(r"\+(\d+)(?:,(\d+))?", line)
                if match:
                    start = int(match.group(1))
                    count = int(match.group(2) or 1)
                    changed_hunks.append((current_file, start, start + count))

        # Map hunks to symbols
        changed_symbols: list[dict] = []
        affected_processes: set[str] = set()
        seen: set[str] = set()

        for file_path, start, end in changed_hunks:
            nodes = self.db.get_nodes_by_file(file_path)
            for node in nodes:
                if node.id in seen:
                    continue
                if node.start_line is None or node.end_line is None:
                    continue
                if node.start_line <= end and node.end_line >= start:
                    seen.add(node.id)
                    changed_symbols.append({
                        "node_id": node.id,
                        "name": node.name,
                        "label": node.label,
                        "file_path": node.file_path,
                        "start_line": node.start_line,
                        "end_line": node.end_line,
                    })
                    # Find processes
                    for pe in self.db.get_edges_from(node.id, edge_type="STEP_IN_PROCESS"):
                        pnode = self.db.get_node_by_id(pe.target_id)
                        if pnode and pnode.label == "Process":
                            affected_processes.add(pnode.name)

        # Risk
        sym_count = len(changed_symbols)
        proc_count = len(affected_processes)
        if sym_count >= 30 or proc_count >= 5:
            risk = "CRITICAL"
        elif sym_count >= 15 or proc_count >= 3:
            risk = "HIGH"
        elif sym_count >= 5:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        return {
            "changed_symbols": changed_symbols,
            "affected_processes": sorted(affected_processes),
            "risk": risk,
        }

    # ── rename ────────────────────────────────────────────────────

    def rename(
        self,
        symbol_name: str,
        new_name: str,
        file_path: str | None = None,
        dry_run: bool = True,
    ) -> dict:
        """Coordinated rename via graph + text search."""
        candidates = self.db.get_nodes_by_name(symbol_name)
        if file_path:
            candidates = [n for n in candidates if n.file_path == file_path]
        if not candidates:
            return {"error": f"Symbol not found: {symbol_name}"}

        target_node = candidates[0]
        edits: list[dict] = []
        seen_locations: set[tuple[str, int]] = set()

        # Graph-based: find references via CALLS and IMPORTS edges
        for edge in self.db.get_edges_to(target_node.id):
            if edge.type not in ("CALLS", "IMPORTS"):
                continue
            src = self.db.get_node_by_id(edge.source_id)
            if src and src.file_path and src.start_line:
                key = (src.file_path, src.start_line)
                if key not in seen_locations:
                    seen_locations.add(key)
                    edits.append({
                        "file_path": src.file_path,
                        "line": src.start_line,
                        "old_text": symbol_name,
                        "new_text": new_name,
                        "confidence": edge.confidence,
                        "source": "graph",
                    })

        # Add the definition itself
        if target_node.file_path and target_node.start_line:
            edits.append({
                "file_path": target_node.file_path,
                "line": target_node.start_line,
                "old_text": symbol_name,
                "new_text": new_name,
                "confidence": 1.0,
                "source": "definition",
            })

        # Text-based: grep for the name
        repo_path = self.db.get_meta("repo_path")
        if repo_path:
            try:
                result = subprocess.run(
                    ["grep", "-rn", "--include=*.py", "--include=*.ts",
                     "--include=*.js", "--include=*.tsx", "--include=*.jsx",
                     symbol_name, repo_path],
                    capture_output=True, text=True, timeout=30,
                )
                for line in result.stdout.splitlines():
                    parts = line.split(":", 2)
                    if len(parts) >= 2:
                        fpath = parts[0]
                        try:
                            lineno = int(parts[1])
                        except ValueError:
                            continue
                        # Make path relative
                        try:
                            rel_path = str(Path(fpath).relative_to(repo_path))
                        except ValueError:
                            rel_path = fpath
                        key = (rel_path, lineno)
                        if key not in seen_locations:
                            seen_locations.add(key)
                            edits.append({
                                "file_path": rel_path,
                                "line": lineno,
                                "old_text": symbol_name,
                                "new_text": new_name,
                                "confidence": 0.5,
                                "source": "text_search",
                            })
            except Exception:
                pass

        # Group by file
        edits_by_file: dict[str, list[dict]] = {}
        for edit in edits:
            edits_by_file.setdefault(edit["file_path"], []).append(edit)

        return {
            "symbol": symbol_name,
            "new_name": new_name,
            "dry_run": dry_run,
            "total_edits": len(edits),
            "edits_by_file": edits_by_file,
        }

    # ── list_repos ────────────────────────────────────────────────

    def list_repos(self) -> list[dict]:
        """Read global registry.json."""
        reg_path = config.REGISTRY_PATH
        if not reg_path.exists():
            return []
        try:
            data = json.loads(reg_path.read_text())
            return [
                {"name": name, **info}
                for name, info in data.items()
            ]
        except Exception:
            return []

    # ── get_repo_context ──────────────────────────────────────────

    def get_repo_context(self, repo_name: str | None = None) -> dict:
        """Stats + staleness check for a repo."""
        stats_raw = self.db.get_meta("stats")
        stats = json.loads(stats_raw) if stats_raw else {}
        indexed_at = self.db.get_meta("indexed_at") or "unknown"
        repo_path = self.db.get_meta("repo_path") or "unknown"
        last_commit = self.db.get_meta("last_commit") or "unknown"

        return {
            "repo_path": repo_path,
            "indexed_at": indexed_at,
            "last_commit": last_commit,
            "stats": stats,
        }

    # ── get_clusters ──────────────────────────────────────────────

    def get_clusters(self, repo_name: str | None = None) -> list[dict]:
        """All community nodes with cohesion."""
        nodes = self.db.get_nodes_by_label("Community")
        return [
            {
                "id": n.id,
                "name": n.name,
                "cohesion": n.cohesion,
                "symbol_count": n.symbol_count,
                "keywords": n.keywords,
                "description": n.description,
            }
            for n in nodes
        ]

    # ── get_processes ─────────────────────────────────────────────

    def get_processes(self, repo_name: str | None = None) -> list[dict]:
        """All process nodes with step counts."""
        nodes = self.db.get_nodes_by_label("Process")
        return [
            {
                "id": n.id,
                "name": n.name,
                "process_type": n.process_type,
                "step_count": n.step_count,
                "entry_point_id": n.entry_point_id,
                "terminal_id": n.terminal_id,
            }
            for n in nodes
        ]

    # ── get_process_detail ────────────────────────────────────────

    def get_process_detail(
        self, repo_name: str | None = None, process_name: str | None = None
    ) -> dict:
        """Step-by-step trace for a specific process."""
        candidates = self.db.get_nodes_by_name(process_name or "")
        process_node = None
        for c in candidates:
            if c.label == "Process":
                process_node = c
                break

        if process_node is None:
            return {"error": f"Process not found: {process_name}"}

        # Get steps via STEP_IN_PROCESS edges
        step_edges = self.db.get_edges_from(process_node.id, edge_type="STEP_IN_PROCESS")
        steps: list[dict] = []
        for edge in step_edges:
            node = self.db.get_node_by_id(edge.target_id)
            if node:
                steps.append({
                    "step": edge.step,
                    "node_id": node.id,
                    "name": node.name,
                    "label": node.label,
                    "file_path": node.file_path,
                    "signature": node.signature,
                })

        steps.sort(key=lambda s: s.get("step") or 0)

        return {
            "process": {
                "id": process_node.id,
                "name": process_node.name,
                "process_type": process_node.process_type,
                "step_count": process_node.step_count,
            },
            "steps": steps,
        }
