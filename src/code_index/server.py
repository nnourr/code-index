"""MCP server exposing code-index tools and resources via stdio."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent, Resource

from code_index import config
from code_index.storage.db import IndexDatabase
from code_index.embeddings.engine import EmbeddingEngine
from code_index.query.engine import QueryEngine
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

    repo_path = _find_repo_root(Path.cwd())
    storage_path = repo_path / config.INDEX_DIR_NAME
    db_path = storage_path / config.DB_FILENAME
    faiss_path = storage_path / config.FAISS_FILENAME

    if not db_path.exists():
        raise RuntimeError(
            f"No code-index database found at {db_path}. "
            "Run `code-index analyze` first."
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
        name="query",
        description=(
            "Hybrid semantic + full-text search across the code knowledge graph. "
            "Returns results grouped by business process."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query_text": {"type": "string", "description": "The search query."},
                "task_context": {"type": "string", "description": "Optional context about the current task."},
                "goal": {"type": "string", "description": "Optional high-level goal to bias results."},
                "limit": {"type": "integer", "description": "Max results per group (default 10).", "default": 10},
                "max_symbols": {"type": "integer", "description": "Max total symbols to consider (default 50).", "default": 50},
                "include_content": {"type": "boolean", "description": "Include full source content in results.", "default": False},
            },
            "required": ["query_text"],
        },
    ),
    Tool(
        name="context",
        description="Get 360-degree context for a symbol: relationships, processes, callers, callees, and metadata.",
        inputSchema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Symbol name to look up."},
                "uid": {"type": "string", "description": "Unique node ID (alternative to name)."},
                "file_path": {"type": "string", "description": "Disambiguate by file path."},
                "include_content": {"type": "boolean", "description": "Include full source content.", "default": False},
            },
        },
    ),
    Tool(
        name="impact",
        description="Blast-radius analysis: BFS traversal to find all symbols affected by changing the target.",
        inputSchema={
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Symbol name to analyze."},
                "direction": {"type": "string", "enum": ["upstream", "downstream"], "description": "Traversal direction (default upstream).", "default": "upstream"},
                "max_depth": {"type": "integer", "description": "Maximum BFS depth (default 5).", "default": 5},
                "include_tests": {"type": "boolean", "description": "Include test files in results.", "default": False},
                "min_confidence": {"type": "number", "description": "Minimum edge confidence threshold (default 0.5).", "default": 0.5},
            },
            "required": ["target"],
        },
    ),
    Tool(
        name="detect_changes",
        description="Map a git diff to affected symbols and processes in the knowledge graph.",
        inputSchema={
            "type": "object",
            "properties": {
                "scope": {"type": "string", "description": "Git diff range (default 'HEAD~1..HEAD').", "default": "HEAD~1..HEAD"},
                "base_ref": {"type": "string", "description": "Base ref for comparison (overrides scope)."},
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
        name="get_clusters",
        description="Get all community/cluster nodes for a repository with cohesion scores and keywords.",
        inputSchema={
            "type": "object",
            "properties": {
                "repo_name": {"type": "string", "description": "Repository name (optional, uses current repo)."},
            },
        },
    ),
]


# ---------------------------------------------------------------------------
# Resource definitions
# ---------------------------------------------------------------------------

RESOURCES: list[Resource] = [
    Resource(uri="code-index://repos", name="Indexed Repositories", description="List of all indexed repositories.", mimeType="application/json"),
    Resource(uri="code-index://repos/{name}/context", name="Repository Context", description="Stats and staleness info for a repository.", mimeType="application/json"),
    Resource(uri="code-index://repos/{name}/clusters", name="Repository Clusters", description="Community clusters detected in a repository.", mimeType="application/json"),
    Resource(uri="code-index://repos/{name}/processes", name="Repository Processes", description="Business processes detected in a repository.", mimeType="application/json"),
    Resource(uri="code-index://repos/{name}/processes/{process}", name="Process Detail", description="Step-by-step trace for a specific process.", mimeType="application/json"),
    Resource(uri="code-index://repos/{name}/symbols/{name}", name="Symbol Detail", description="Full context for a specific symbol.", mimeType="application/json"),
    Resource(uri="code-index://repos/{name}/stats", name="Repository Stats", description="Index statistics for a repository.", mimeType="application/json"),
]


# ---------------------------------------------------------------------------
# Resource URI parser
# ---------------------------------------------------------------------------


def _parse_resource_uri(uri: str) -> dict[str, str]:
    """Extract path segments from a code-index:// URI."""
    path = uri.replace("code-index://", "")
    parts = path.strip("/").split("/")

    result: dict[str, str] = {}
    if len(parts) >= 2:
        result["name"] = parts[1]
    if len(parts) >= 3:
        result["section"] = parts[2]
    if len(parts) >= 4:
        result["detail"] = parts[3]

    return result


# ---------------------------------------------------------------------------
# Dispatchers
# ---------------------------------------------------------------------------

_TOOL_FORMATTERS = {
    "query": lambda e, a: format_query_result(
        e.query(query_text=a["query_text"], task_context=a.get("task_context"),
                goal=a.get("goal"), limit=a.get("limit", 10),
                max_symbols=a.get("max_symbols", 50), include_content=a.get("include_content", False))
    ),
    "context": lambda e, a: format_context_result(
        e.context(name=a.get("name"), uid=a.get("uid"),
                  file_path=a.get("file_path"), include_content=a.get("include_content", False))
    ),
    "impact": lambda e, a: format_impact_result(
        e.impact(target=a["target"], direction=a.get("direction", "upstream"),
                 max_depth=a.get("max_depth", 5), include_tests=a.get("include_tests", False),
                 min_confidence=a.get("min_confidence", 0.5))
    ),
    "detect_changes": lambda e, a: format_changes_result(
        e.detect_changes(scope=a.get("scope", "HEAD~1..HEAD"),
                         base_ref=a.get("base_ref"), repo_path=a.get("repo_path"))
    ),
    "rename": lambda e, a: format_rename_result(
        e.rename(symbol_name=a["symbol_name"], new_name=a["new_name"],
                 file_path=a.get("file_path"), dry_run=a.get("dry_run", True))
    ),
    "list_repos": lambda e, a: format_repos_result(e.list_repos()),
    "get_clusters": lambda e, a: format_clusters_result(
        e.get_clusters(repo_name=a.get("repo_name"))
    ),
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

    if not repo_name:
        return json.dumps(engine.list_repos(), indent=2, default=str)

    if section == "context":
        return json.dumps(engine.get_repo_context(repo_name=repo_name), indent=2, default=str)
    if section == "clusters":
        return json.dumps(engine.get_clusters(repo_name=repo_name), indent=2, default=str)
    if section == "processes" and parsed.get("detail"):
        return json.dumps(
            engine.get_process_detail(repo_name=repo_name, process_name=parsed["detail"]),
            indent=2, default=str,
        )
    if section == "processes":
        return json.dumps(engine.get_processes(repo_name=repo_name), indent=2, default=str)
    if section == "symbols" and parsed.get("detail"):
        return json.dumps(engine.context(name=parsed["detail"]), indent=2, default=str)
    if section == "stats":
        return json.dumps(engine.get_repo_context(repo_name=repo_name), indent=2, default=str)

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
