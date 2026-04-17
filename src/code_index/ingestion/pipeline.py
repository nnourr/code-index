"""Full indexing pipeline: discover, parse, resolve, embed, persist."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from code_index import config
from code_index.config import EdgeType
from code_index.graph.models import KnowledgeGraph, Node, Edge, make_node_id
from code_index.storage.db import IndexDatabase
from code_index.ingestion.filesystem import discover_files, create_file_folder_nodes
from code_index.ingestion.python_parser import PythonParser
from code_index.ingestion.typescript_parser import TypeScriptParser
from code_index.ingestion.parser_base import (
    BaseParser,
    ParseResult,
    ParsedCall,
    ParsedHeritage,
    ParsedImport,
    ParsedSymbol,
)
from code_index.ingestion.import_resolver import resolve_imports, build_symbol_table
from code_index.ingestion.call_processor import process_calls
from code_index.ingestion.heritage_processor import process_heritage
from code_index.ingestion.community_processor import process_communities
from code_index.ingestion.process_detector import detect_processes
from code_index.embeddings.engine import EmbeddingEngine


# Bumped whenever the ParseResult serialization format or parser output shape
# changes — existing cache entries are invalidated on mismatch.
PARSE_CACHE_VERSION = "1"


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


def _hash_file(path: Path) -> str:
    """Return SHA-256 hex digest of a file's contents."""
    h = hashlib.sha256()
    try:
        h.update(path.read_bytes())
    except OSError:
        return ""
    return h.hexdigest()


def _compute_file_hashes(
    repo_path: Path, files: list[tuple[Path, str]],
) -> dict[str, str]:
    """Return ``{relative_path: sha256_hex}`` for every discovered file."""
    return {
        str(abs_path.relative_to(repo_path)): _hash_file(abs_path)
        for abs_path, _lang in files
    }


def _get_changed_files_from_git(
    repo_path: Path, old_head: str, new_head: str,
) -> set[str] | None:
    """Get relative paths of files changed between two commits.

    Returns ``None`` if the diff cannot be computed (e.g., *old_head* was
    garbage-collected after a rebase).
    """
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", f"{old_head}..{new_head}"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            return {line.strip() for line in result.stdout.splitlines() if line.strip()}
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        pass
    # Non-zero return code means the old commit is unreachable (rebase,
    # force-push, shallow clone, etc.) — signal that we can't determine.
    return None


def detect_changed_files(
    repo_path: Path,
    old_head: str | None,
    new_head: str | None,
    current_hashes: dict[str, str],
    stored_hashes: dict[str, str],
) -> set[str] | None:
    """Determine which files changed since the last index.

    Uses a two-layer strategy:

    1. **git diff** between the old and new HEAD for committed changes.
       If the old commit is unreachable (rebase / force-push) this returns
       ``None`` to signal "fall back to full re-index".
    2. **Content hashes** — every file's SHA-256 is compared against the
       hash stored at last index time.  This catches uncommitted edits
       *and* avoids re-processing files whose content hasn't actually
       changed since the last run (the key fix for repeated incremental
       runs on a dirty working tree).

    Returns a set of relative file paths whose content differs from the
    last index, or ``None`` if change detection is not possible.
    """
    if not old_head or not new_head:
        return None

    # Layer 1: committed changes via git diff
    if old_head != new_head:
        committed = _get_changed_files_from_git(repo_path, old_head, new_head)
        if committed is None:
            # Old commit unreachable — can't determine, full re-index
            return None
    else:
        committed = set()

    # Layer 2: content-hash comparison catches uncommitted changes AND
    # filters out files git reports as changed but whose content on disk
    # matches what was already indexed (e.g., a file was changed then
    # reverted, or a previous incremental run already indexed it).
    changed: set[str] = set()

    # Files present now that differ from their stored hash (modified or new)
    for rel_path, cur_hash in current_hashes.items():
        if cur_hash != stored_hashes.get(rel_path, ""):
            changed.add(rel_path)

    # Files that were indexed before but are now deleted
    for rel_path in stored_hashes:
        if rel_path not in current_hashes:
            changed.add(rel_path)

    return changed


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


def _parsed_symbol_to_dict(sym: ParsedSymbol) -> dict:
    return {
        "name": sym.name,
        "kind": sym.kind,
        "start_line": sym.start_line,
        "end_line": sym.end_line,
        "signature": sym.signature,
        "docstring": sym.docstring,
        "content": sym.content,
        "is_exported": sym.is_exported,
        "parent_name": sym.parent_name,
        "children": [_parsed_symbol_to_dict(c) for c in sym.children],
    }


def _dict_to_parsed_symbol(d: dict) -> ParsedSymbol:
    return ParsedSymbol(
        name=d["name"],
        kind=d["kind"],
        start_line=d["start_line"],
        end_line=d["end_line"],
        signature=d["signature"],
        docstring=d["docstring"],
        content=d["content"],
        is_exported=d["is_exported"],
        parent_name=d["parent_name"],
        children=[_dict_to_parsed_symbol(c) for c in d.get("children", [])],
    )


def _serialize_parse_result(pr: ParseResult) -> str:
    return json.dumps(
        {
            "symbols": [_parsed_symbol_to_dict(s) for s in pr.symbols],
            "imports": [
                {
                    "module_path": i.module_path,
                    "imported_names": i.imported_names,
                    "alias": i.alias,
                    "is_relative": i.is_relative,
                    "line": i.line,
                }
                for i in pr.imports
            ],
            "calls": [
                {
                    "callee_name": c.callee_name,
                    "receiver": c.receiver,
                    "line": c.line,
                    "arg_count": c.arg_count,
                }
                for c in pr.calls
            ],
            "heritage": [
                {
                    "child_name": h.child_name,
                    "parent_name": h.parent_name,
                    "kind": h.kind,
                }
                for h in pr.heritage
            ],
        }
    )


def _deserialize_parse_result(raw: str) -> ParseResult:
    d = json.loads(raw)
    return ParseResult(
        symbols=[_dict_to_parsed_symbol(s) for s in d.get("symbols", [])],
        imports=[ParsedImport(**i) for i in d.get("imports", [])],
        calls=[ParsedCall(**c) for c in d.get("calls", [])],
        heritage=[ParsedHeritage(**h) for h in d.get("heritage", [])],
    )


@dataclass
class _GraphBuildResult:
    """Internal result from the shared graph-building phases (1-7)."""
    graph: KnowledgeGraph
    files: list[tuple[Path, str]]
    parse_results: dict[str, ParseResult]
    freshly_parsed: set[str]
    stats: dict


def _build_graph(
    repo_path: Path,
    on_progress: Callable[[PipelineProgress], None] | None = None,
    parse_cache: dict[str, ParseResult] | None = None,
    files: list[tuple[Path, str]] | None = None,
) -> _GraphBuildResult:
    """Shared phases 1-7: discover, parse, resolve imports/calls/heritage, detect communities/processes.

    When *parse_cache* is provided, files whose relative path appears in the
    cache reuse the cached :class:`ParseResult` and skip tree-sitter entirely.
    Callers are responsible for ensuring cache entries correspond to the
    current on-disk content (typically by filtering on content hash first).

    Returns the fully-built in-memory graph and associated metadata.
    """
    stats: dict = {
        "files": 0,
        "nodes": 0,
        "edges": 0,
        "communities": 0,
        "processes": 0,
        "embeddings": 0,
        "parse_cache_hits": 0,
    }

    graph = KnowledgeGraph()

    # ── Phase 1: FILE DISCOVERY (0-5%) ─────────────────────────────
    _emit(on_progress, "FILE DISCOVERY", 0.0, "Scanning repository...")
    if files is None:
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
    freshly_parsed: set[str] = set()
    total_files = len(files)

    for i, (abs_path, language) in enumerate(files):
        rel_path = str(abs_path.relative_to(repo_path))

        cached = parse_cache.get(rel_path) if parse_cache else None
        if cached is not None:
            result = cached
            stats["parse_cache_hits"] += 1
        else:
            parser = parsers.get(language)
            if parser is None:
                continue

            try:
                source = abs_path.read_text(encoding="utf-8", errors="replace")
                result = parser.parse_file(abs_path, source)
            except Exception:
                continue
            freshly_parsed.add(rel_path)

        parse_results[rel_path] = result

        symbol_nodes = _symbols_to_nodes(rel_path, language, result.symbols)
        for node in symbol_nodes:
            graph.add_node(node)

        file_node_id = make_node_id(rel_path, abs_path.name, "File", 0)
        for node in symbol_nodes:
            graph.add_edge(
                Edge(source_id=file_node_id, target_id=node.id, type=EdgeType.CONTAINS)
            )

        percent = 5.0 + (20.0 * (i + 1) / max(total_files, 1))
        _emit(on_progress, "AST PARSING", percent, f"Parsed {i + 1}/{total_files} files")

    # ── Phase 3: IMPORT RESOLUTION (25-40%) ───────────────────────
    _emit(on_progress, "IMPORT RESOLUTION", 25.0, "Resolving imports...")
    import_edges = resolve_imports(graph, files, parse_results, repo_path)
    for edge in import_edges:
        graph.add_edge(edge)
    symbol_table = build_symbol_table(graph, parse_results)
    _emit(on_progress, "IMPORT RESOLUTION", 40.0, f"Resolved {len(import_edges)} import edges")

    # ── Phase 4: CALL PROCESSING (40-55%) ─────────────────────────
    _emit(on_progress, "CALL PROCESSING", 40.0, "Tracing function calls...")
    call_edges = process_calls(graph, parse_results, symbol_table)
    for edge in call_edges:
        graph.add_edge(edge)
    _emit(on_progress, "CALL PROCESSING", 55.0, f"Traced {len(call_edges)} call edges")

    # ── Phase 5: HERITAGE (55-65%) ────────────────────────────────
    _emit(on_progress, "HERITAGE", 55.0, "Processing inheritance...")
    heritage_edges = process_heritage(graph, parse_results, symbol_table)
    _emit(on_progress, "HERITAGE", 65.0, f"Found {len(heritage_edges)} heritage edges")

    # ── Phase 6: COMMUNITY DETECTION (65-75%) ─────────────────────
    _emit(on_progress, "COMMUNITY DETECTION", 65.0, "Detecting communities...")
    community_nodes, member_of_edges = process_communities(graph)
    for node in community_nodes:
        graph.add_node(node)
    for edge in member_of_edges:
        graph.add_edge(edge)
    stats["communities"] = len(community_nodes)
    _emit(on_progress, "COMMUNITY DETECTION", 75.0, f"Detected {len(community_nodes)} communities")

    # ── Phase 7: PROCESS DETECTION (75-85%) ───────────────────────
    _emit(on_progress, "PROCESS DETECTION", 75.0, "Detecting processes...")
    community_memberships: dict[str, str] = {}
    for edge in member_of_edges:
        community_memberships[edge.source_id] = edge.target_id
    process_nodes, step_edges = detect_processes(graph, community_memberships=community_memberships)
    for node in process_nodes:
        graph.add_node(node)
    for edge in step_edges:
        graph.add_edge(edge)
    stats["processes"] = len(process_nodes)
    _emit(on_progress, "PROCESS DETECTION", 85.0, f"Detected {len(process_nodes)} processes")

    stats["nodes"] = graph.node_count
    stats["edges"] = graph.edge_count

    return _GraphBuildResult(
        graph=graph,
        files=files,
        parse_results=parse_results,
        freshly_parsed=freshly_parsed,
        stats=stats,
    )


def _persist_parse_cache(
    db: IndexDatabase,
    build: _GraphBuildResult,
    current_hashes: dict[str, str],
) -> None:
    """Write freshly-parsed results to the parse cache and prune deleted files."""
    entries = [
        (rel_path, current_hashes[rel_path], _serialize_parse_result(pr))
        for rel_path, pr in build.parse_results.items()
        if rel_path in build.freshly_parsed and rel_path in current_hashes
    ]
    if entries:
        db.upsert_parse_cache(entries)
    db.prune_parse_cache(set(current_hashes.keys()))
    db.set_meta("parse_cache_version", PARSE_CACHE_VERSION)


def _load_parse_cache(
    db: IndexDatabase, current_hashes: dict[str, str],
) -> dict[str, ParseResult]:
    """Load cached parse results whose stored hash matches *current_hashes*.

    Entries whose hash has diverged — or whose JSON fails to deserialize —
    are silently skipped so the file gets re-parsed.
    """
    stored_version = db.get_meta("parse_cache_version")
    if stored_version != PARSE_CACHE_VERSION:
        db.clear_parse_cache()
        return {}

    cached: dict[str, ParseResult] = {}
    for rel_path, (cached_hash, pr_json) in db.get_parse_cache_entries().items():
        if current_hashes.get(rel_path) != cached_hash:
            continue
        try:
            cached[rel_path] = _deserialize_parse_result(pr_json)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    return cached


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

    try:
        storage_path = repo_path / config.INDEX_DIR_NAME
        storage_path.mkdir(parents=True, exist_ok=True)
        db_path = storage_path / config.DB_FILENAME
        faiss_path = storage_path / config.FAISS_FILENAME

        files = discover_files(repo_path)
        current_hashes = _compute_file_hashes(repo_path, files)

        parse_cache: dict[str, ParseResult] = {}
        if db_path.exists():
            # A re-index against an existing DB (e.g. --force) can still
            # reuse cached parses for files whose content hasn't changed.
            db = IndexDatabase(db_path)
            db.initialize()
            try:
                parse_cache = _load_parse_cache(db, current_hashes)
            finally:
                db.close()

        build = _build_graph(
            repo_path, on_progress, parse_cache=parse_cache, files=files,
        )
        graph = build.graph
        stats = build.stats

        # ── Phase 8: PERSIST TO SQLITE (85-90%) ───────────────────────
        _emit(on_progress, "PERSIST TO SQLITE", 85.0, "Saving to database...")

        db = IndexDatabase(db_path)
        db.initialize()
        try:
            db.load_graph(graph)

            git_head = get_git_head(repo_path)
            if git_head:
                db.set_meta("git_head", git_head)
            db.set_meta("indexed_at", datetime.now().isoformat())
            db.set_meta("repo_path", str(repo_path))

            # Store content hashes so incremental runs can compare
            db.set_meta("file_hashes", json.dumps(current_hashes))
            _persist_parse_cache(db, build, current_hashes)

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
            stats={},
            duration_seconds=round(duration, 2),
            error=str(exc),
        )


def run_incremental_pipeline(
    repo_path: Path,
    on_progress: Callable[[PipelineProgress], None] | None = None,
    skip_embeddings: bool = False,
) -> PipelineResult:
    """Incremental indexing pipeline.

    Detects which files changed since the last index via ``git diff`` and
    only re-embeds nodes from those files.  All other phases (parsing,
    import resolution, community detection, etc.) run in full to maintain
    graph correctness — they are fast compared to embedding.

    Falls back to :func:`run_pipeline` when incremental indexing is not
    possible (no previous git HEAD, unreachable commit, missing DB).
    """
    storage_path = repo_path / config.INDEX_DIR_NAME
    db_path = storage_path / config.DB_FILENAME
    faiss_path = storage_path / config.FAISS_FILENAME

    # ── Check if incremental is possible ──────────────────────────
    if not db_path.exists():
        _emit(on_progress, "INCREMENTAL", 0.0, "No existing index — full indexing")
        return run_pipeline(repo_path, on_progress, skip_embeddings)

    db = IndexDatabase(db_path)
    db.initialize()
    old_head = db.get_meta("git_head")
    stored_hashes_raw = db.get_meta("file_hashes")
    # Cache lookup happens after we have current_hashes — load entries up-front
    # while the connection is open to avoid a second open/close cycle.
    raw_cache_entries = db.get_parse_cache_entries()
    cache_version = db.get_meta("parse_cache_version")
    db.close()

    stored_hashes: dict[str, str] = {}
    if stored_hashes_raw:
        try:
            stored_hashes = json.loads(stored_hashes_raw)
        except (json.JSONDecodeError, ValueError):
            pass

    new_head = get_git_head(repo_path)

    # If we have no stored hashes (first run on old index), fall back to
    # git-only detection for backwards compat; subsequent runs will have hashes.
    if not stored_hashes and old_head and new_head and old_head == new_head:
        # Same commit, no stored hashes — can't determine uncommitted changes
        # accurately without hashes. Fall back to full re-index so we can
        # establish the hash baseline.
        _emit(on_progress, "INCREMENTAL", 0.0, "No file hashes stored — full indexing to establish baseline")
        return run_pipeline(repo_path, on_progress, skip_embeddings)

    # Discover current files and compute content hashes
    _emit(on_progress, "INCREMENTAL", 0.0, "Computing file hashes...")
    current_files = discover_files(repo_path)
    current_hashes = _compute_file_hashes(repo_path, current_files)

    changed_files = detect_changed_files(
        repo_path, old_head, new_head, current_hashes, stored_hashes,
    )

    if changed_files is None:
        _emit(on_progress, "INCREMENTAL", 0.0, "Cannot detect changes — full indexing")
        return run_pipeline(repo_path, on_progress, skip_embeddings)

    if not changed_files:
        _emit(on_progress, "INCREMENTAL", 100.0, "No files changed since last index")
        return PipelineResult(
            success=True,
            stats={"files_changed": 0, "skipped": True},
            duration_seconds=0.0,
        )

    _emit(
        on_progress,
        "INCREMENTAL",
        0.0,
        f"Detected {len(changed_files)} changed file(s) — incremental indexing",
    )

    # Build the parse cache from entries whose content hash is still current.
    # A version mismatch invalidates everything — the parser or serialization
    # format has changed and cached output may no longer match fresh parses.
    parse_cache: dict[str, ParseResult] = {}
    if cache_version == PARSE_CACHE_VERSION:
        for rel_path, (cached_hash, pr_json) in raw_cache_entries.items():
            if current_hashes.get(rel_path) != cached_hash:
                continue
            try:
                parse_cache[rel_path] = _deserialize_parse_result(pr_json)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue

    # ── Run full graph build (phases 1-7) ─────────────────────────
    start_time = time.monotonic()

    try:
        storage_path.mkdir(parents=True, exist_ok=True)

        build = _build_graph(
            repo_path, on_progress, parse_cache=parse_cache, files=current_files,
        )
        graph = build.graph
        stats = build.stats
        stats["files_changed"] = len(changed_files)

        # ── Persist to SQLite (phase 8) ───────────────────────────
        _emit(on_progress, "PERSIST TO SQLITE", 85.0, "Saving to database...")

        db = IndexDatabase(db_path)
        db.initialize()
        try:
            db.load_graph(graph)

            git_head = get_git_head(repo_path)
            if git_head:
                db.set_meta("git_head", git_head)
            db.set_meta("indexed_at", datetime.now().isoformat())
            db.set_meta("repo_path", str(repo_path))
            db.set_meta("file_hashes", json.dumps(current_hashes))
            _persist_parse_cache(db, build, current_hashes)

            _emit(
                on_progress,
                "PERSIST TO SQLITE",
                90.0,
                f"Persisted {stats['nodes']} nodes, {stats['edges']} edges",
            )

            # ── Incremental embedding (phase 9) ──────────────────
            if not skip_embeddings:
                _emit(on_progress, "EMBEDDING", 90.0, "Incremental embedding...")
                engine = EmbeddingEngine()
                all_nodes = list(graph.iter_nodes())

                def _embed_progress(pct: float, msg: str) -> None:
                    overall = 90.0 + pct * 10.0
                    _emit(on_progress, "EMBEDDING", overall, msg)

                freshly_embedded = engine.build_index_incremental(
                    all_nodes, db, changed_files, faiss_path,
                    on_progress=_embed_progress,
                )
                engine.save(faiss_path)

                embeddable = [
                    n for n in all_nodes if n.label in config.EMBEDDABLE_LABELS
                ]
                stats["embeddings"] = len(embeddable)
                stats["embeddings_fresh"] = freshly_embedded

                _emit(
                    on_progress,
                    "EMBEDDING",
                    100.0,
                    f"Embeddings: {freshly_embedded} fresh, "
                    f"{stats['embeddings'] - freshly_embedded} cached",
                )
            else:
                _emit(on_progress, "EMBEDDING", 100.0, "Skipped embeddings")
        finally:
            db.close()

        # ── Update global registry (phase 10) ────────────────────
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
            stats={},
            duration_seconds=round(duration, 2),
            error=str(exc),
        )
