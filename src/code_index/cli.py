"""CLI entry point for code-index."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import click

from code_index import config


@click.group()
@click.version_option(package_name="code-index")
def main() -> None:
    """Code Index -- knowledge graph for codebases."""


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------


@main.command()
@click.argument("path", default=".")
@click.option("--force", "-f", is_flag=True, help="Force full re-index from scratch.")
@click.option(
    "--embeddings/--no-embeddings",
    default=True,
    help="Generate vector embeddings (default: on).",
)
@click.option("--verbose", "-v", is_flag=True, help="Show detailed progress.")
def analyze(path: str, force: bool, embeddings: bool, verbose: bool) -> None:
    """Index a repository.

    Without --force, automatically runs an incremental update if an
    existing index is found — only re-embedding nodes from changed files.
    """
    from code_index.ingestion.pipeline import (
        run_pipeline,
        run_incremental_pipeline,
        PipelineProgress,
    )

    repo_path = Path(path).resolve()
    if not repo_path.is_dir():
        click.echo(f"Error: {repo_path} is not a directory.", err=True)
        sys.exit(1)

    storage_path = repo_path / config.INDEX_DIR_NAME
    db_path = storage_path / config.DB_FILENAME

    def on_progress(progress: PipelineProgress) -> None:
        if verbose:
            click.echo(
                f"  [{progress.phase}] {progress.percent:5.1f}% — {progress.message}"
            )
        else:
            click.echo(
                f"  {progress.phase}: {progress.message}",
                nl=True,
            )

    # Use incremental pipeline when an existing index is found (unless --force)
    incremental = db_path.exists() and not force

    if incremental:
        click.echo(f"Incremental update for {repo_path} ...")
        result = run_incremental_pipeline(
            repo_path,
            on_progress=on_progress,
            skip_embeddings=not embeddings,
        )
    else:
        click.echo(f"Indexing {repo_path} ...")
        result = run_pipeline(
            repo_path,
            on_progress=on_progress,
            skip_embeddings=not embeddings,
        )

    if result.success:
        stats = result.stats

        if stats.get("skipped"):
            click.echo("\nNo changes detected — index is up to date.")
            return

        parts = [f"\nDone in {result.duration_seconds:.1f}s"]
        if stats.get("files_changed") is not None:
            parts.append(f"  Changed:     {stats['files_changed']} file(s)")
        parts.extend([
            f"  Files:       {stats.get('files', 0)}",
            f"  Nodes:       {stats.get('nodes', 0)}",
            f"  Edges:       {stats.get('edges', 0)}",
            f"  Communities: {stats.get('communities', 0)}",
            f"  Processes:   {stats.get('processes', 0)}",
            f"  Embeddings:  {stats.get('embeddings', 0)}",
        ])
        if stats.get("embeddings_fresh") is not None:
            cached = stats.get("embeddings", 0) - stats["embeddings_fresh"]
            parts.append(
                f"    ({stats['embeddings_fresh']} fresh, {cached} cached)"
            )
        click.echo("\n".join(parts))
    else:
        click.echo(f"\nIndexing failed: {result.error}", err=True)
        sys.exit(1)


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


@main.command()
def status() -> None:
    """Show index status for current repo."""
    from code_index.storage.db import IndexDatabase

    repo_path = _find_repo_root(Path.cwd())
    storage_path = repo_path / config.INDEX_DIR_NAME
    db_path = storage_path / config.DB_FILENAME

    if not db_path.exists():
        click.echo("No code-index found for this repository.")
        click.echo(f"  Looked in: {storage_path}")
        click.echo("  Run `code-index analyze` to index.")
        return

    db = IndexDatabase(db_path)
    db.initialize()
    try:
        indexed_at = db.get_meta("indexed_at") or "unknown"
        repo_meta_path = db.get_meta("repo_path") or str(repo_path)
        last_commit = db.get_meta("git_head") or "unknown"
        stats_raw = db.get_meta("stats")
        stats = json.loads(stats_raw) if stats_raw else {}

        click.echo(f"Repository:  {repo_meta_path}")
        click.echo(f"Index path:  {storage_path}")
        click.echo(f"Indexed at:  {indexed_at}")
        click.echo(f"Last commit: {last_commit}")

        if stats:
            click.echo(
                f"\n  Files:       {stats.get('files', 0)}\n"
                f"  Nodes:       {stats.get('nodes', 0)}\n"
                f"  Edges:       {stats.get('edges', 0)}\n"
                f"  Communities: {stats.get('communities', 0)}\n"
                f"  Processes:   {stats.get('processes', 0)}\n"
                f"  Embeddings:  {stats.get('embeddings', 0)}"
            )

        # Check for staleness
        faiss_path = storage_path / config.FAISS_FILENAME
        if not faiss_path.exists():
            click.echo("\n  Warning: No embeddings file found. Re-run with --embeddings.")
    finally:
        db.close()


# ---------------------------------------------------------------------------
# clean
# ---------------------------------------------------------------------------


@main.command()
@click.option("--force", "-f", is_flag=True, help="Skip confirmation prompt.")
@click.option("--all", "clean_all", is_flag=True, help="Clean all indexed repos.")
def clean(force: bool, clean_all: bool) -> None:
    """Delete code-index data."""
    if clean_all:
        registry_path = config.REGISTRY_PATH
        if not registry_path.exists():
            click.echo("No registry found. Nothing to clean.")
            return

        try:
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            registry = {}

        if not registry:
            click.echo("Registry is empty. Nothing to clean.")
            return

        if not force:
            click.echo(f"This will delete index data for {len(registry)} repositories:")
            for name, info in registry.items():
                click.echo(f"  - {name} ({info.get('path', '?')})")
            if not click.confirm("Proceed?"):
                return

        for name, info in registry.items():
            sp = info.get("storage_path")
            if sp and Path(sp).exists():
                shutil.rmtree(sp)
                click.echo(f"Deleted {sp}")

        registry_path.unlink(missing_ok=True)
        click.echo("Registry removed.")
    else:
        repo_path = _find_repo_root(Path.cwd())
        storage_path = repo_path / config.INDEX_DIR_NAME

        if not storage_path.exists():
            click.echo("No code-index data found for this repository.")
            return

        if not force:
            click.echo(f"This will delete: {storage_path}")
            if not click.confirm("Proceed?"):
                return

        shutil.rmtree(storage_path)
        click.echo(f"Deleted {storage_path}")

        # Remove from registry
        registry_path = config.REGISTRY_PATH
        if registry_path.exists():
            try:
                registry = json.loads(registry_path.read_text(encoding="utf-8"))
                repo_name = repo_path.name
                if repo_name in registry:
                    del registry[repo_name]
                    registry_path.write_text(
                        json.dumps(registry, indent=2, default=str),
                        encoding="utf-8",
                    )
            except (json.JSONDecodeError, OSError):
                pass


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------


@main.command("list")
def list_cmd() -> None:
    """List all indexed repositories."""
    registry_path = config.REGISTRY_PATH
    if not registry_path.exists():
        click.echo("No indexed repositories found.")
        click.echo("Run `code-index analyze <path>` to index a repository.")
        return

    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        click.echo("Error reading registry.")
        return

    if not registry:
        click.echo("No indexed repositories found.")
        return

    click.echo("Indexed repositories:\n")
    for name, info in registry.items():
        stats = info.get("stats", {})
        click.echo(
            f"  {name}\n"
            f"    Path:       {info.get('path', '?')}\n"
            f"    Indexed at: {info.get('indexed_at', '?')}\n"
            f"    Nodes:      {stats.get('nodes', 0)}  "
            f"Edges: {stats.get('edges', 0)}  "
            f"Processes: {stats.get('processes', 0)}"
        )


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


@main.command()
@click.argument("query")
@click.option("--repo", "-r", default=None, help="Repository name to search.")
@click.option("--limit", "-l", default=5, help="Max results (default 5).")
def search(query: str, repo: str | None, limit: int) -> None:
    """Search the knowledge graph."""
    from code_index.storage.db import IndexDatabase
    from code_index.embeddings.engine import EmbeddingEngine
    from code_index.query.engine import QueryEngine

    # Resolve which DB to use
    if repo:
        registry_path = config.REGISTRY_PATH
        if not registry_path.exists():
            click.echo("No registry found. Index a repo first.", err=True)
            sys.exit(1)
        try:
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            click.echo("Error reading registry.", err=True)
            sys.exit(1)
        info = registry.get(repo)
        if not info:
            click.echo(f"Repository '{repo}' not found in registry.", err=True)
            sys.exit(1)
        storage_path = Path(info["storage_path"])
    else:
        repo_root = _find_repo_root(Path.cwd())
        storage_path = repo_root / config.INDEX_DIR_NAME

    db_path = storage_path / config.DB_FILENAME
    faiss_path = storage_path / config.FAISS_FILENAME

    if not db_path.exists():
        click.echo("No code-index database found. Run `code-index analyze` first.", err=True)
        sys.exit(1)

    db = IndexDatabase(db_path)
    db.initialize()
    try:
        embeddings: EmbeddingEngine | None = None
        if faiss_path.exists():
            embeddings = EmbeddingEngine()
            embeddings.load(faiss_path, db)

        engine = QueryEngine(db, embeddings)
        result = engine.query(query_text=query, limit=limit)

        # Print results
        processes = result.get("processes", [])
        ungrouped = result.get("symbols", [])

        if not processes and not ungrouped:
            click.echo("No results found.")
            return

        if processes:
            click.echo("Results by process:\n")
            for proc in processes:
                matched = proc.get("matched_symbols", [])
                click.echo(
                    f"  [{proc.get('process_type', '?')}] {proc['process_name']} "
                    f"(matched: {len(matched)})"
                )
                for sym_name in matched:
                    click.echo(f"    - {sym_name}")
                click.echo()

        if ungrouped:
            click.echo("Other symbols:\n")
            for sym in ungrouped:
                click.echo(
                    f"  - {sym.get('name', sym['node_id'])} "
                    f"({sym.get('label', '?')}) "
                    f"score={sym.get('rrf_score', 0):.2f}"
                )
    finally:
        db.close()


# ---------------------------------------------------------------------------
# mcp
# ---------------------------------------------------------------------------


@main.command()
def mcp() -> None:
    """Start MCP server (stdio)."""
    import asyncio

    from code_index.server import main as server_main

    asyncio.run(server_main())


# ---------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------


@main.command()
@click.argument("path", default=".")
@click.option("--skip-index", is_flag=True, help="Skip indexing (configure only).")
@click.option("--force", "-f", is_flag=True, help="Re-index even if already indexed.")
def setup(path: str, skip_index: bool, force: bool) -> None:
    """Set up code-index for a repository.

    Indexes the repo, configures the MCP server, installs skills, and
    creates CLAUDE.md guidelines — everything needed for Claude Code to
    use the knowledge graph automatically.
    """
    from code_index.setup import run_setup

    repo_path = Path(path).resolve()
    if not repo_path.is_dir():
        click.echo(f"Error: {repo_path} is not a directory.", err=True)
        sys.exit(1)
    if not (repo_path / ".git").exists():
        click.echo(f"Error: {repo_path} is not a git repository.", err=True)
        sys.exit(1)

    run_setup(repo_path, skip_index=skip_index, force_index=force)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _find_repo_root(start: Path) -> Path:
    """Walk up directories to find a repo containing .code-index/."""
    current = start.resolve()
    while current != current.parent:
        if (current / config.INDEX_DIR_NAME).is_dir():
            return current
        current = current.parent
    return start.resolve()


if __name__ == "__main__":
    main()
