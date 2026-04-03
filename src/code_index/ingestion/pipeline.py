"""Full indexing pipeline: discover, parse, resolve, embed, persist."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from code_index import config
from code_index.graph.models import KnowledgeGraph, Node, Edge, make_node_id
from code_index.storage.db import IndexDatabase
from code_index.ingestion.filesystem import discover_files, create_file_folder_nodes
from code_index.ingestion.python_parser import PythonParser
from code_index.ingestion.typescript_parser import TypeScriptParser
from code_index.ingestion.parser_base import BaseParser, ParseResult, ParsedSymbol
from code_index.ingestion.import_resolver import resolve_imports, build_symbol_table
from code_index.ingestion.call_processor import process_calls
from code_index.ingestion.heritage_processor import process_heritage
from code_index.ingestion.community_processor import process_communities
from code_index.ingestion.process_detector import detect_processes
from code_index.embeddings.engine import EmbeddingEngine


@dataclass
class PipelineProgress:
    phase: str
    percent: float
    message: str


@dataclass
class PipelineResult:
    success: bool
    stats: dict
    duration_seconds: float
    error: str | None = None


def _emit(
    on_progress: Callable[[PipelineProgress], None] | None,
    phase: str,
    percent: float,
    message: str,
) -> None:
    """Helper to fire a progress callback if one was provided."""
    if on_progress is not None:
        on_progress(PipelineProgress(phase=phase, percent=percent, message=message))


def _symbols_to_nodes(
    file_path: str, language: str, symbols: list[ParsedSymbol]
) -> list[Node]:
    """Convert ParsedSymbols (including nested children) to Node objects."""
    nodes: list[Node] = []
    for symbol in symbols:
        node_id = make_node_id(file_path, symbol.name, symbol.kind, symbol.start_line)
        nodes.append(
            Node(
                id=node_id,
                name=symbol.name,
                label=symbol.kind,
                file_path=file_path,
                start_line=symbol.start_line,
                end_line=symbol.end_line,
                language=language,
                is_exported=symbol.is_exported,
                signature=symbol.signature,
                docstring=symbol.docstring,
                content=symbol.content,
            )
        )
        # Recurse into children (e.g. class methods)
        if symbol.children:
            nodes.extend(_symbols_to_nodes(file_path, language, symbol.children))
    return nodes


def get_git_head(repo_path: Path) -> str | None:
    """Get current git HEAD commit hash via subprocess."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        pass
    return None


def update_registry(repo_path: Path, storage_path: Path, stats: dict) -> None:
    """Add/update entry in ~/.code-index/registry.json."""
    registry_path = config.REGISTRY_PATH
    registry_path.parent.mkdir(parents=True, exist_ok=True)

    registry: dict = {}
    if registry_path.is_file():
        try:
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            registry = {}

    repo_name = repo_path.name
    registry[repo_name] = {
        "path": str(repo_path),
        "storage_path": str(storage_path),
        "indexed_at": datetime.now().isoformat(),
        "stats": stats,
    }

    registry_path.write_text(
        json.dumps(registry, indent=2, default=str), encoding="utf-8"
    )


def run_pipeline(
    repo_path: Path,
    on_progress: Callable[[PipelineProgress], None] | None = None,
    skip_embeddings: bool = False,
) -> PipelineResult:
    """Full indexing pipeline.

    Phases:
      1. FILE DISCOVERY        (0-5%)
      2. AST PARSING           (5-25%)
      3. IMPORT RESOLUTION     (25-40%)
      4. CALL PROCESSING       (40-55%)
      5. HERITAGE              (55-65%)
      6. COMMUNITY DETECTION   (65-75%)
      7. PROCESS DETECTION     (75-85%)
      8. PERSIST TO SQLITE     (85-90%)
      9. EMBEDDING             (90-100%) -- skip if *skip_embeddings*
     10. UPDATE GLOBAL REGISTRY
    """
    start_time = time.monotonic()
    stats: dict = {
        "files": 0,
        "nodes": 0,
        "edges": 0,
        "communities": 0,
        "processes": 0,
        "embeddings": 0,
    }

    try:
        # ── Paths ──────────────────────────────────────────────────────
        storage_path = repo_path / config.INDEX_DIR_NAME
        storage_path.mkdir(parents=True, exist_ok=True)
        db_path = storage_path / config.DB_FILENAME
        faiss_path = storage_path / config.FAISS_FILENAME

        graph = KnowledgeGraph()

        # ── Phase 1: FILE DISCOVERY (0-5%) ─────────────────────────────
        _emit(on_progress, "FILE DISCOVERY", 0.0, "Scanning repository...")
        files = discover_files(repo_path)
        stats["files"] = len(files)
        _emit(on_progress, "FILE DISCOVERY", 5.0, f"Found {len(files)} files")

        # Create File and Folder nodes
        file_folder_nodes, file_folder_edges = create_file_folder_nodes(repo_path, files)
        for node in file_folder_nodes:
            graph.add_node(node)
        for edge in file_folder_edges:
            graph.add_edge(edge)

        # ── Phase 2: AST PARSING (5-25%) ───────────────────────────────
        _emit(on_progress, "AST PARSING", 5.0, "Parsing source files...")

        parsers: dict[str, BaseParser] = {
            "python": PythonParser(),
            "typescript": TypeScriptParser("typescript"),
            "javascript": TypeScriptParser("javascript"),
        }

        parse_results: dict[str, ParseResult] = {}
        total_files = len(files)

        for i, (abs_path, language) in enumerate(files):
            rel_path = str(abs_path.relative_to(repo_path))
            parser = parsers.get(language)
            if parser is None:
                continue

            try:
                source = abs_path.read_text(encoding="utf-8", errors="replace")
                result = parser.parse_file(abs_path, source)
            except Exception:
                # Skip files that fail to parse
                continue

            parse_results[rel_path] = result

            # Convert symbols to nodes and add to graph
            symbol_nodes = _symbols_to_nodes(rel_path, language, result.symbols)
            for node in symbol_nodes:
                graph.add_node(node)

            # Create CONTAINS edges from File node to symbol nodes
            file_node_id = make_node_id(rel_path, abs_path.name, "File", 0)
            for node in symbol_nodes:
                # Only top-level symbols get a CONTAINS edge from the file
                graph.add_edge(
                    Edge(source_id=file_node_id, target_id=node.id, type="CONTAINS")
                )

            percent = 5.0 + (20.0 * (i + 1) / max(total_files, 1))
            _emit(
                on_progress,
                "AST PARSING",
                percent,
                f"Parsed {i + 1}/{total_files} files",
            )

        # ── Phase 3: IMPORT RESOLUTION (25-40%) ───────────────────────
        _emit(on_progress, "IMPORT RESOLUTION", 25.0, "Resolving imports...")

        # resolve_imports expects list[tuple[Path, str]] with relative paths
        relative_files = [
            (Path(rel_path), language)
            for (abs_path, language) in files
            for rel_path in [str(abs_path.relative_to(repo_path))]
        ]
        import_edges = resolve_imports(graph, relative_files, parse_results, repo_path)
        for edge in import_edges:
            graph.add_edge(edge)

        # Build the symbol table for subsequent phases
        symbol_table = build_symbol_table(graph, parse_results)

        _emit(
            on_progress,
            "IMPORT RESOLUTION",
            40.0,
            f"Resolved {len(import_edges)} import edges",
        )

        # ── Phase 4: CALL PROCESSING (40-55%) ─────────────────────────
        _emit(on_progress, "CALL PROCESSING", 40.0, "Tracing function calls...")
        call_edges = process_calls(graph, parse_results, symbol_table)
        for edge in call_edges:
            graph.add_edge(edge)
        _emit(
            on_progress,
            "CALL PROCESSING",
            55.0,
            f"Traced {len(call_edges)} call edges",
        )

        # ── Phase 5: HERITAGE (55-65%) ────────────────────────────────
        _emit(on_progress, "HERITAGE", 55.0, "Processing inheritance...")
        heritage_edges = process_heritage(graph, parse_results, symbol_table)
        # heritage_processor already adds edges to the graph internally
        _emit(
            on_progress,
            "HERITAGE",
            65.0,
            f"Found {len(heritage_edges)} heritage edges",
        )

        # ── Phase 6: COMMUNITY DETECTION (65-75%) ─────────────────────
        _emit(on_progress, "COMMUNITY DETECTION", 65.0, "Detecting communities...")
        community_nodes, member_of_edges = process_communities(graph)
        for node in community_nodes:
            graph.add_node(node)
        for edge in member_of_edges:
            graph.add_edge(edge)
        stats["communities"] = len(community_nodes)
        _emit(
            on_progress,
            "COMMUNITY DETECTION",
            75.0,
            f"Detected {len(community_nodes)} communities",
        )

        # ── Phase 7: PROCESS DETECTION (75-85%) ───────────────────────
        _emit(on_progress, "PROCESS DETECTION", 75.0, "Detecting processes...")

        # Build community membership map from MEMBER_OF edges
        community_memberships: dict[str, str] = {}
        for edge in member_of_edges:
            community_memberships[edge.source_id] = edge.target_id

        process_nodes, step_edges = detect_processes(
            graph, community_memberships=community_memberships
        )
        for node in process_nodes:
            graph.add_node(node)
        for edge in step_edges:
            graph.add_edge(edge)
        stats["processes"] = len(process_nodes)
        _emit(
            on_progress,
            "PROCESS DETECTION",
            85.0,
            f"Detected {len(process_nodes)} processes",
        )

        # ── Phase 8: PERSIST TO SQLITE (85-90%) ───────────────────────
        _emit(on_progress, "PERSIST TO SQLITE", 85.0, "Saving to database...")
        stats["nodes"] = graph.node_count
        stats["edges"] = graph.edge_count

        db = IndexDatabase(db_path)
        db.initialize()
        try:
            db.load_graph(graph)

            # Store repo metadata
            git_head = get_git_head(repo_path)
            if git_head:
                db.set_meta("git_head", git_head)
            db.set_meta("indexed_at", datetime.now().isoformat())
            db.set_meta("repo_path", str(repo_path))

            _emit(
                on_progress,
                "PERSIST TO SQLITE",
                90.0,
                f"Persisted {stats['nodes']} nodes, {stats['edges']} edges",
            )

            # ── Phase 9: EMBEDDING (90-100%) ──────────────────────────
            if not skip_embeddings:
                _emit(on_progress, "EMBEDDING", 90.0, "Generating embeddings...")
                engine = EmbeddingEngine()
                all_nodes = list(graph.iter_nodes())

                def _embed_progress(pct: float, msg: str) -> None:
                    overall = 90.0 + pct * 10.0
                    _emit(on_progress, "EMBEDDING", overall, msg)

                engine.build_index(all_nodes, db, on_progress=_embed_progress)
                engine.save(faiss_path)

                # Count how many were actually embedded
                embeddable = [
                    n for n in all_nodes if n.label in config.EMBEDDABLE_LABELS
                ]
                stats["embeddings"] = len(embeddable)

                _emit(
                    on_progress,
                    "EMBEDDING",
                    100.0,
                    f"Generated {stats['embeddings']} embeddings",
                )
            else:
                _emit(on_progress, "EMBEDDING", 100.0, "Skipped embeddings")
        finally:
            db.close()

        # ── Phase 10: UPDATE GLOBAL REGISTRY ──────────────────────────
        update_registry(repo_path, storage_path, stats)

        duration = time.monotonic() - start_time
        return PipelineResult(
            success=True,
            stats=stats,
            duration_seconds=round(duration, 2),
        )

    except Exception as exc:
        duration = time.monotonic() - start_time
        return PipelineResult(
            success=False,
            stats=stats,
            duration_seconds=round(duration, 2),
            error=str(exc),
        )
