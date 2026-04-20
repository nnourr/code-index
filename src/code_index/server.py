"""MCP server exposing code-index tools and resources via stdio."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent, Resource

from code_index import config
from code_index.storage.db import IndexDatabase
from code_index.embeddings.engine import EmbeddingEngine
from code_index.query.engine import QueryEngine

logger = logging.getLogger(__name__)
from code_index.server_formatters import (
    format_changes_result,
    format_clusters_result,
    format_context_result,
    format_impact_result,
    format_query_result,
    format_rename_result,
    format_repos_result,
)

# ---------------------------------------------------------------------------
# Lazy singleton state
# ---------------------------------------------------------------------------

_engine: QueryEngine | None = None
_db: IndexDatabase | None = None


def _get_engine() -> QueryEngine:
    """Lazy-load DB + FAISS on first use."""
    global _engine, _db

    if _engine is not None:
        return _engine

    override = os.environ.get("CODE_INDEX_REPO")
    repo_path = _find_repo_root(Path(override) if override else Path.cwd())
    storage_path = repo_path / config.INDEX_DIR_NAME
    db_path = storage_path / config.DB_FILENAME
    faiss_path = storage_path / config.FAISS_FILENAME

    if not db_path.exists():
        logger.info("No index found for %s — auto-indexing now…", repo_path)
        from code_index.ingestion.pipeline import run_pipeline

        result = run_pipeline(repo_path, skip_embeddings=False)
        if not result.success:
            raise RuntimeError(
                f"Auto-indexing failed for {repo_path}: {result.error}"
            )
        logger.info(
            "Auto-index complete in %.1fs — %d nodes, %d edges",
            result.duration_seconds,
            result.stats.get("nodes", 0),
            result.stats.get("edges", 0),
        )
    else:
        # Existing index found — run incremental update to pick up changes
        from code_index.ingestion.pipeline import run_incremental_pipeline

        result = run_incremental_pipeline(repo_path, skip_embeddings=False)
        if result.success and not result.stats.get("skipped"):
            logger.info(
                "Incremental update in %.1fs — %d changed file(s), "
                "%d nodes, %d edges",
                result.duration_seconds,
                result.stats.get("files_changed", 0),
                result.stats.get("nodes", 0),
                result.stats.get("edges", 0),
            )

    _db = IndexDatabase(db_path)
    _db.initialize()

    embeddings: EmbeddingEngine | None = None
    if faiss_path.exists():
        embeddings = EmbeddingEngine()
        embeddings.load(faiss_path, _db)

    _engine = QueryEngine(_db, embeddings)
    return _engine


def _find_repo_root(start: Path) -> Path:
    """Walk up to find a directory containing .code-index/."""
    current = start.resolve()
    while current != current.parent:
        if (current / config.INDEX_DIR_NAME).is_dir():
            return current
        current = current.parent
    return start.resolve()


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

TOOLS: list[Tool] = [
    Tool(
        name="search",
        description=(
            "Unified search: if query matches a known symbol name, returns full "
            "context (relationships, processes); otherwise performs hybrid "
            "semantic + full-text search across the knowledge graph."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query_text": {"type": "string", "description": "The search query or symbol name."},
                "task_context": {"type": "string", "description": "Optional context about the current task."},
                "goal": {"type": "string", "description": "Optional high-level goal to bias results."},
                "limit": {"type": "integer", "description": "Max results (default 10).", "default": 10},
                "max_symbols": {"type": "integer", "description": "Max total symbols to consider (default 50).", "default": 50},
                "include_content": {"type": "boolean", "description": "Include full source content in results.", "default": False},
            },
            "required": ["query_text"],
        },
    ),
    Tool(
        name="trace_dependencies",
        description=(
            "Dependency tracing with depth grouping and confidence decay. "
            "Finds all symbols affected by changing the target."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Symbol name to analyze."},
                "dependents": {"type": "boolean", "description": "Include what depends on target (default true).", "default": True},
                "dependencies": {"type": "boolean", "description": "Include what target depends on (default false).", "default": False},
                "max_depth": {"type": "integer", "description": "Maximum traversal depth (default 5).", "default": 5},
                "include_tests": {"type": "boolean", "description": "Include test files in results.", "default": False},
                "min_confidence": {"type": "number", "description": "Minimum edge confidence threshold (default 0.5).", "default": 0.5},
            },
            "required": ["target"],
        },
    ),
    Tool(
        name="diff_analysis",
        description="Map a git diff to affected symbols and processes in the knowledge graph.",
        inputSchema={
            "type": "object",
            "properties": {
                "diff_spec": {"type": "string", "description": "Git diff range or base ref (default 'HEAD~1..HEAD').", "default": "HEAD~1..HEAD"},
                "repo_path": {"type": "string", "description": "Path to the git repository."},
            },
        },
    ),
    Tool(
        name="rename",
        description="Plan a coordinated rename across the codebase using graph relationships and text search.",
        inputSchema={
            "type": "object",
            "properties": {
                "symbol_name": {"type": "string", "description": "Current symbol name."},
                "new_name": {"type": "string", "description": "Desired new name."},
                "file_path": {"type": "string", "description": "Disambiguate by file path."},
                "dry_run": {"type": "boolean", "description": "Preview changes without applying (default true).", "default": True},
            },
            "required": ["symbol_name", "new_name"],
        },
    ),
    Tool(
        name="list_repos",
        description="List all repositories that have been indexed by code-index.",
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="explore_structure",
        description="Get community clusters AND folder hierarchy for a repository in one call.",
        inputSchema={
            "type": "object",
            "properties": {
                "repo_name": {"type": "string", "description": "Repository name (optional, uses current repo)."},
            },
        },
    ),
    Tool(
        name="health_check",
        description="Report index staleness, coverage metrics, and overall health.",
        inputSchema={"type": "object", "properties": {}},
    ),
]


# ---------------------------------------------------------------------------
# Resource definitions
# ---------------------------------------------------------------------------

RESOURCES: list[Resource] = [
    Resource(uri="code-index://overview", name="Overview", description="List of all indexed repositories.", mimeType="application/json"),
    Resource(uri="code-index://repo/{name}", name="Repository Info", description="Stats and context for a repository.", mimeType="application/json"),
    Resource(uri="code-index://repo/{name}/modules", name="Modules", description="Community modules detected in a repository.", mimeType="application/json"),
    Resource(uri="code-index://repo/{name}/flows", name="Flows", description="Execution flows detected in a repository.", mimeType="application/json"),
    Resource(uri="code-index://repo/{name}/flows/{flow_name}", name="Flow Detail", description="Step-by-step trace for a specific flow.", mimeType="application/json"),
    Resource(uri="code-index://repo/{name}/symbol/{qualified}", name="Symbol Detail", description="Full context for a specific symbol.", mimeType="application/json"),
    Resource(uri="code-index://repo/{name}/metrics", name="Metrics", description="Index health metrics for a repository.", mimeType="application/json"),
]


# ---------------------------------------------------------------------------
# Resource URI parser
# ---------------------------------------------------------------------------


def _parse_resource_uri(uri: str) -> dict[str, str]:
    """Extract path segments from a code-index:// URI."""
    path = uri.replace("code-index://", "")
    parts = path.strip("/").split("/")

    result: dict[str, str] = {}
    if parts[0] == "overview":
        result["section"] = "overview"
        return result

    if len(parts) >= 2 and parts[0] == "repo":
        result["name"] = parts[1]
    if len(parts) >= 3:
        result["section"] = parts[2]
    if len(parts) >= 4:
        result["detail"] = parts[3]

    return result


# ---------------------------------------------------------------------------
# Dispatchers
# ---------------------------------------------------------------------------


def _format_search_result(result: dict) -> str:
    """Format a unified search result based on its mode."""
    if result.get("mode") == "context":
        return format_context_result(result)
    return format_query_result(result)


def _format_trace_result(result: dict) -> str:
    """Format trace_dependencies output."""
    parts: list[str] = []
    if "dependents" in result:
        parts.append("## Dependents (what depends on target)\n\n")
        parts.append(format_impact_result(result["dependents"]))
    if "dependencies" in result:
        parts.append("\n## Dependencies (what target depends on)\n\n")
        parts.append(format_impact_result(result["dependencies"]))
    return "\n".join(parts) if parts else "No results."


def _format_explore_result(result: dict) -> str:
    """Format explore_structure output."""
    parts: list[str] = [format_clusters_result(result.get("clusters", []))]
    folder_tree = result.get("folder_tree", {})
    if folder_tree:
        parts.append("\n## Folder Hierarchy\n")
        for folder, children in sorted(folder_tree.items()):
            parts.append(f"- **{folder}/** — {', '.join(children[:10])}")
            if len(children) > 10:
                parts.append(f"  ... and {len(children) - 10} more")
    return "\n".join(parts)


def _format_health_result(result: dict) -> str:
    """Format health_check output."""
    meta = result.get("meta", {})
    lines = [
        "## Index Health\n",
        f"- **Repository:** {meta.get('repo_name', 'unknown')}",
        f"- **Nodes:** {result.get('node_count', 0):,}",
        f"- **Edges:** {result.get('edge_count', 0):,}",
        f"- **Symbols:** {result.get('symbol_count', 0):,}",
        f"- **Coverage:** {result.get('coverage', 0):.1%}",
    ]
    staleness = result.get("staleness_hours")
    if staleness is not None:
        lines.append(f"- **Staleness:** {staleness:.1f} hours")
    healthy = result.get("healthy", False)
    lines.append(f"- **Status:** {'Healthy' if healthy else 'Needs re-indexing'}")
    return "\n".join(lines)


_TOOL_FORMATTERS = {
    "search": lambda e, a: _format_search_result(
        e.search(query_text=a["query_text"], task_context=a.get("task_context"),
                 goal=a.get("goal"), limit=a.get("limit", 10),
                 max_symbols=a.get("max_symbols", 50), include_content=a.get("include_content", False))
    ),
    "trace_dependencies": lambda e, a: _format_trace_result(
        e.trace_dependencies(target=a["target"],
                             dependents=a.get("dependents", True),
                             dependencies=a.get("dependencies", False),
                             max_depth=a.get("max_depth", 5),
                             include_tests=a.get("include_tests", False),
                             min_confidence=a.get("min_confidence", 0.5))
    ),
    "diff_analysis": lambda e, a: format_changes_result(
        e.diff_analysis(diff_spec=a.get("diff_spec", "HEAD~1..HEAD"),
                        repo_path=a.get("repo_path"))
    ),
    "rename": lambda e, a: format_rename_result(
        e.rename(symbol_name=a["symbol_name"], new_name=a["new_name"],
                 file_path=a.get("file_path"), dry_run=a.get("dry_run", True))
    ),
    "list_repos": lambda e, a: format_repos_result(e.list_repos()),
    "explore_structure": lambda e, a: _format_explore_result(
        e.explore_structure(repo_name=a.get("repo_name"))
    ),
    "health_check": lambda e, a: _format_health_result(e.health_check()),
}


def _dispatch_tool(engine: QueryEngine, name: str, args: dict[str, Any]) -> str:
    """Route a tool call to the appropriate QueryEngine method and format."""
    handler = _TOOL_FORMATTERS.get(name)
    if handler is None:
        return f"**Error:** Unknown tool `{name}`."
    return handler(engine, args)


def _dispatch_resource(engine: QueryEngine, uri: str) -> str:
    """Route a resource read to the appropriate QueryEngine method."""
    parsed = _parse_resource_uri(uri)
    section = parsed.get("section")
    repo_name = parsed.get("name")

    if section == "overview" or not repo_name:
        return json.dumps(engine.list_repos(), indent=2, default=str)

    if not section:
        return json.dumps(engine.get_repo_context(repo_name=repo_name), indent=2, default=str)
    if section == "modules":
        return json.dumps(engine.get_clusters(repo_name=repo_name), indent=2, default=str)
    if section == "flows" and parsed.get("detail"):
        return json.dumps(
            engine.get_process_detail(repo_name=repo_name, process_name=parsed["detail"]),
            indent=2, default=str,
        )
    if section == "flows":
        return json.dumps(engine.get_processes(repo_name=repo_name), indent=2, default=str)
    if section == "symbol" and parsed.get("detail"):
        return json.dumps(engine.context(name=parsed["detail"]), indent=2, default=str)
    if section == "metrics":
        return json.dumps(engine.health_check(), indent=2, default=str)

    return json.dumps({"error": f"Unknown resource: {uri}"})


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


async def main() -> None:
    """Run the MCP server over stdio."""
    server = Server("code-index")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return TOOLS

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
        try:
            engine = _get_engine()
            text = _dispatch_tool(engine, name, arguments)
        except Exception as exc:
            text = f"**Error:** {exc}"
        return [TextContent(type="text", text=text)]

    @server.list_resources()
    async def list_resources() -> list[Resource]:
        return RESOURCES

    @server.read_resource()
    async def read_resource(uri: str) -> str:
        try:
            engine = _get_engine()
            return _dispatch_resource(engine, uri)
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    async with stdio_server() as (read, write):
        init_options = server.create_initialization_options()
        await server.run(read, write, init_options)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
