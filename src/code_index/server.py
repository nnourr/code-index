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

    # Find the current repo's index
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
                "query_text": {
                    "type": "string",
                    "description": "The search query.",
                },
                "task_context": {
                    "type": "string",
                    "description": "Optional context about the current task.",
                },
                "goal": {
                    "type": "string",
                    "description": "Optional high-level goal to bias results.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max results per group (default 10).",
                    "default": 10,
                },
                "max_symbols": {
                    "type": "integer",
                    "description": "Max total symbols to consider (default 50).",
                    "default": 50,
                },
                "include_content": {
                    "type": "boolean",
                    "description": "Include full source content in results.",
                    "default": False,
                },
            },
            "required": ["query_text"],
        },
    ),
    Tool(
        name="context",
        description=(
            "Get 360-degree context for a symbol: relationships, processes, "
            "callers, callees, and metadata."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Symbol name to look up.",
                },
                "uid": {
                    "type": "string",
                    "description": "Unique node ID (alternative to name).",
                },
                "file_path": {
                    "type": "string",
                    "description": "Disambiguate by file path.",
                },
                "include_content": {
                    "type": "boolean",
                    "description": "Include full source content.",
                    "default": False,
                },
            },
        },
    ),
    Tool(
        name="impact",
        description=(
            "Blast-radius analysis: BFS traversal to find all symbols "
            "affected by changing the target."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Symbol name to analyze.",
                },
                "direction": {
                    "type": "string",
                    "enum": ["upstream", "downstream"],
                    "description": "Traversal direction (default upstream).",
                    "default": "upstream",
                },
                "max_depth": {
                    "type": "integer",
                    "description": "Maximum BFS depth (default 5).",
                    "default": 5,
                },
                "include_tests": {
                    "type": "boolean",
                    "description": "Include test files in results.",
                    "default": False,
                },
                "min_confidence": {
                    "type": "number",
                    "description": "Minimum edge confidence threshold (default 0.5).",
                    "default": 0.5,
                },
            },
            "required": ["target"],
        },
    ),
    Tool(
        name="detect_changes",
        description=(
            "Map a git diff to affected symbols and processes in the "
            "knowledge graph."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "scope": {
                    "type": "string",
                    "description": "Git diff range (default 'HEAD~1..HEAD').",
                    "default": "HEAD~1..HEAD",
                },
                "base_ref": {
                    "type": "string",
                    "description": "Base ref for comparison (overrides scope).",
                },
                "repo_path": {
                    "type": "string",
                    "description": "Path to the git repository.",
                },
            },
        },
    ),
    Tool(
        name="rename",
        description=(
            "Plan a coordinated rename across the codebase using graph "
            "relationships and text search."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "symbol_name": {
                    "type": "string",
                    "description": "Current symbol name.",
                },
                "new_name": {
                    "type": "string",
                    "description": "Desired new name.",
                },
                "file_path": {
                    "type": "string",
                    "description": "Disambiguate by file path.",
                },
                "dry_run": {
                    "type": "boolean",
                    "description": "Preview changes without applying (default true).",
                    "default": True,
                },
            },
            "required": ["symbol_name", "new_name"],
        },
    ),
    Tool(
        name="list_repos",
        description="List all repositories that have been indexed by code-index.",
        inputSchema={
            "type": "object",
            "properties": {},
        },
    ),
    Tool(
        name="get_clusters",
        description=(
            "Get all community/cluster nodes for a repository with cohesion "
            "scores and keywords."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "repo_name": {
                    "type": "string",
                    "description": "Repository name (optional, uses current repo).",
                },
            },
        },
    ),
]


# ---------------------------------------------------------------------------
# Resource definitions
# ---------------------------------------------------------------------------

RESOURCES: list[Resource] = [
    Resource(
        uri="code-index://repos",
        name="Indexed Repositories",
        description="List of all indexed repositories.",
        mimeType="application/json",
    ),
    Resource(
        uri="code-index://repos/{name}/context",
        name="Repository Context",
        description="Stats and staleness info for a repository.",
        mimeType="application/json",
    ),
    Resource(
        uri="code-index://repos/{name}/clusters",
        name="Repository Clusters",
        description="Community clusters detected in a repository.",
        mimeType="application/json",
    ),
    Resource(
        uri="code-index://repos/{name}/processes",
        name="Repository Processes",
        description="Business processes detected in a repository.",
        mimeType="application/json",
    ),
    Resource(
        uri="code-index://repos/{name}/processes/{process}",
        name="Process Detail",
        description="Step-by-step trace for a specific process.",
        mimeType="application/json",
    ),
    Resource(
        uri="code-index://repos/{name}/symbols/{name}",
        name="Symbol Detail",
        description="Full context for a specific symbol.",
        mimeType="application/json",
    ),
    Resource(
        uri="code-index://repos/{name}/stats",
        name="Repository Stats",
        description="Index statistics for a repository.",
        mimeType="application/json",
    ),
]


# ---------------------------------------------------------------------------
# Markdown formatters
# ---------------------------------------------------------------------------


def _format_query_result(data: dict) -> str:
    """Format query() output as markdown."""
    lines: list[str] = ["## Search Results\n"]

    processes = data.get("processes", [])
    if processes:
        lines.append("### By Process\n")
        for proc in processes:
            lines.append(
                f"**{proc['name']}** "
                f"(type: {proc.get('process_type', 'unknown')}, "
                f"steps: {proc.get('step_count', '?')}, "
                f"score: {proc['aggregate_score']:.2f})"
            )
            for sym in proc.get("symbols", []):
                content_note = ""
                if sym.get("signature"):
                    content_note = f" — `{sym['signature']}`"
                lines.append(
                    f"  - `{sym.get('name', sym['node_id'])}` "
                    f"({sym.get('label', '?')}) "
                    f"score={sym.get('score', 0):.2f}"
                    f"{content_note}"
                )
            lines.append("")

    ungrouped = data.get("symbols", [])
    if ungrouped:
        lines.append("### Ungrouped Symbols\n")
        for sym in ungrouped:
            lines.append(
                f"- `{sym.get('name', sym['node_id'])}` "
                f"({sym.get('label', '?')}) "
                f"score={sym.get('score', 0):.2f}"
            )
        lines.append("")

    hint = data.get("hint", "")
    if hint:
        lines.append(f"> **Next step:** {hint}")

    return "\n".join(lines)


def _format_context_result(data: dict) -> str:
    """Format context() output as markdown."""
    if "error" in data:
        return f"**Error:** {data['error']}"

    sym = data.get("symbol", {})
    lines: list[str] = [
        f"## {sym.get('label', '')} `{sym.get('name', '')}`\n",
        f"- **File:** `{sym.get('file_path', '?')}`",
        f"- **Lines:** {sym.get('start_line', '?')}–{sym.get('end_line', '?')}",
        f"- **Language:** {sym.get('language', '?')}",
        f"- **Exported:** {sym.get('is_exported', False)}",
    ]

    if sym.get("signature"):
        lines.append(f"- **Signature:** `{sym['signature']}`")
    if sym.get("docstring"):
        lines.append(f"- **Docstring:** {sym['docstring']}")
    if sym.get("content"):
        lines.append(f"\n```\n{sym['content']}\n```")

    incoming = data.get("incoming", {})
    if incoming:
        lines.append("\n### Incoming Relationships\n")
        for edge_type, entries in incoming.items():
            lines.append(f"**{edge_type}:**")
            for e in entries:
                lines.append(
                    f"  - `{e['name']}` ({e['label']}) "
                    f"in `{e.get('file_path', '?')}` "
                    f"confidence={e.get('confidence', 1.0):.1f}"
                )

    outgoing = data.get("outgoing", {})
    if outgoing:
        lines.append("\n### Outgoing Relationships\n")
        for edge_type, entries in outgoing.items():
            lines.append(f"**{edge_type}:**")
            for e in entries:
                lines.append(
                    f"  - `{e['name']}` ({e['label']}) "
                    f"in `{e.get('file_path', '?')}` "
                    f"confidence={e.get('confidence', 1.0):.1f}"
                )

    processes = data.get("processes", [])
    if processes:
        lines.append("\n### Process Participation\n")
        for p in processes:
            lines.append(f"- **{p['name']}** (step {p.get('step', '?')})")

    hint = data.get("hint", "")
    if hint:
        lines.append(f"\n> **Next step:** {hint}")

    return "\n".join(lines)


def _format_impact_result(data: dict) -> str:
    """Format impact() output as markdown."""
    if "error" in data:
        return f"**Error:** {data['error']}"

    target = data.get("target", {})
    lines: list[str] = [
        f"## Impact Analysis: `{target.get('name', '?')}`\n",
        f"- **Risk:** {data.get('risk', '?')}",
        f"- **Summary:** {data.get('summary', '')}",
    ]

    procs = data.get("affected_processes", [])
    if procs:
        lines.append(f"- **Affected Processes:** {', '.join(procs)}")

    by_depth = data.get("byDepth", {})
    if by_depth:
        lines.append("\n### Affected Symbols by Depth\n")
        for depth_str, info in sorted(by_depth.items(), key=lambda x: int(x[0])):
            label = info.get("label", "")
            syms = info.get("symbols", [])
            lines.append(f"**Depth {depth_str}** — {label} ({len(syms)} symbols)")
            for s in syms:
                lines.append(
                    f"  - `{s['name']}` ({s['label']}) "
                    f"in `{s.get('file_path', '?')}` "
                    f"via {s.get('edge_type', '?')} "
                    f"confidence={s.get('confidence', 1.0):.1f}"
                )
            lines.append("")

    hint = data.get("hint", "")
    if hint:
        lines.append(f"> **Next step:** {hint}")

    return "\n".join(lines)


def _format_changes_result(data: dict) -> str:
    """Format detect_changes() output as markdown."""
    if "error" in data:
        return f"**Error:** {data['error']}"

    lines: list[str] = [
        "## Detected Changes\n",
        f"- **Risk:** {data.get('risk', '?')}",
        f"- **Changed symbols:** {len(data.get('changed_symbols', []))}",
    ]

    procs = data.get("affected_processes", [])
    if procs:
        lines.append(f"- **Affected processes:** {', '.join(procs)}")

    symbols = data.get("changed_symbols", [])
    if symbols:
        lines.append("\n### Changed Symbols\n")
        for s in symbols:
            lines.append(
                f"- `{s['name']}` ({s['label']}) "
                f"in `{s.get('file_path', '?')}` "
                f"lines {s.get('start_line', '?')}–{s.get('end_line', '?')}"
            )

    lines.append(
        "\n> **Next step:** Use `impact(target: '<symbol>')` to check the "
        "blast radius of a changed symbol."
    )

    return "\n".join(lines)


def _format_rename_result(data: dict) -> str:
    """Format rename() output as markdown."""
    if "error" in data:
        return f"**Error:** {data['error']}"

    lines: list[str] = [
        f"## Rename Plan: `{data.get('symbol', '?')}` -> `{data.get('new_name', '?')}`\n",
        f"- **Dry run:** {data.get('dry_run', True)}",
        f"- **Total edits:** {data.get('total_edits', 0)}",
    ]

    edits_by_file = data.get("edits_by_file", {})
    if edits_by_file:
        lines.append("\n### Edits by File\n")
        for fpath, edits in edits_by_file.items():
            lines.append(f"**`{fpath}`** ({len(edits)} edits)")
            for e in edits:
                lines.append(
                    f"  - Line {e.get('line', '?')}: "
                    f"`{e.get('old_text', '')}` -> `{e.get('new_text', '')}` "
                    f"(confidence={e.get('confidence', 0):.1f}, "
                    f"source={e.get('source', '?')})"
                )
            lines.append("")

    lines.append(
        "\n> **Next step:** Review the edits above and apply them to your codebase."
    )

    return "\n".join(lines)


def _format_repos_result(data: list[dict]) -> str:
    """Format list_repos() output as markdown."""
    if not data:
        return "No indexed repositories found. Run `code-index analyze` to index a repo."

    lines: list[str] = ["## Indexed Repositories\n"]
    for repo in data:
        stats = repo.get("stats", {})
        lines.append(
            f"- **{repo.get('name', '?')}** — "
            f"`{repo.get('path', '?')}` "
            f"({stats.get('nodes', 0)} nodes, "
            f"{stats.get('edges', 0)} edges, "
            f"indexed {repo.get('indexed_at', '?')})"
        )

    lines.append(
        "\n> **Next step:** Use `query(query_text: '...')` to search a repository."
    )

    return "\n".join(lines)


def _format_clusters_result(data: list[dict]) -> str:
    """Format get_clusters() output as markdown."""
    if not data:
        return "No clusters found."

    lines: list[str] = ["## Code Clusters\n"]
    for c in data:
        kw = ", ".join(c.get("keywords", []) or [])
        lines.append(
            f"- **{c.get('name', '?')}** — "
            f"cohesion={c.get('cohesion', 0):.2f}, "
            f"{c.get('symbol_count', 0)} symbols"
        )
        if kw:
            lines.append(f"  Keywords: {kw}")
        if c.get("description"):
            lines.append(f"  {c['description']}")

    lines.append(
        "\n> **Next step:** Use `query(query_text: '...')` to search within a cluster."
    )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Resource helpers
# ---------------------------------------------------------------------------


def _parse_resource_uri(uri: str) -> dict[str, str]:
    """Extract path segments from a code-index:// URI."""
    # code-index://repos -> {}
    # code-index://repos/{name}/context -> {name: ...}
    # code-index://repos/{name}/processes/{process} -> {name: ..., process: ...}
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
        await server.run(read, write)


def _dispatch_tool(engine: QueryEngine, name: str, args: dict[str, Any]) -> str:
    """Route a tool call to the appropriate QueryEngine method and format."""
    if name == "query":
        result = engine.query(
            query_text=args["query_text"],
            task_context=args.get("task_context"),
            goal=args.get("goal"),
            limit=args.get("limit", 10),
            max_symbols=args.get("max_symbols", 50),
            include_content=args.get("include_content", False),
        )
        return _format_query_result(result)

    elif name == "context":
        result = engine.context(
            name=args.get("name"),
            uid=args.get("uid"),
            file_path=args.get("file_path"),
            include_content=args.get("include_content", False),
        )
        return _format_context_result(result)

    elif name == "impact":
        result = engine.impact(
            target=args["target"],
            direction=args.get("direction", "upstream"),
            max_depth=args.get("max_depth", 5),
            include_tests=args.get("include_tests", False),
            min_confidence=args.get("min_confidence", 0.5),
        )
        return _format_impact_result(result)

    elif name == "detect_changes":
        result = engine.detect_changes(
            scope=args.get("scope", "HEAD~1..HEAD"),
            base_ref=args.get("base_ref"),
            repo_path=args.get("repo_path"),
        )
        return _format_changes_result(result)

    elif name == "rename":
        result = engine.rename(
            symbol_name=args["symbol_name"],
            new_name=args["new_name"],
            file_path=args.get("file_path"),
            dry_run=args.get("dry_run", True),
        )
        return _format_rename_result(result)

    elif name == "list_repos":
        result = engine.list_repos()
        return _format_repos_result(result)

    elif name == "get_clusters":
        result = engine.get_clusters(
            repo_name=args.get("repo_name"),
        )
        return _format_clusters_result(result)

    else:
        return f"**Error:** Unknown tool `{name}`."


def _dispatch_resource(engine: QueryEngine, uri: str) -> str:
    """Route a resource read to the appropriate QueryEngine method."""
    parsed = _parse_resource_uri(uri)
    section = parsed.get("section")
    repo_name = parsed.get("name")

    # code-index://repos
    if not repo_name:
        return json.dumps(engine.list_repos(), indent=2, default=str)

    # code-index://repos/{name}/context
    if section == "context":
        return json.dumps(
            engine.get_repo_context(repo_name=repo_name), indent=2, default=str
        )

    # code-index://repos/{name}/clusters
    if section == "clusters":
        return json.dumps(
            engine.get_clusters(repo_name=repo_name), indent=2, default=str
        )

    # code-index://repos/{name}/processes/{process}
    if section == "processes" and parsed.get("detail"):
        return json.dumps(
            engine.get_process_detail(
                repo_name=repo_name, process_name=parsed["detail"]
            ),
            indent=2,
            default=str,
        )

    # code-index://repos/{name}/processes
    if section == "processes":
        return json.dumps(
            engine.get_processes(repo_name=repo_name), indent=2, default=str
        )

    # code-index://repos/{name}/symbols/{symbol_name}
    if section == "symbols" and parsed.get("detail"):
        return json.dumps(
            engine.context(name=parsed["detail"]), indent=2, default=str
        )

    # code-index://repos/{name}/stats
    if section == "stats":
        return json.dumps(
            engine.get_repo_context(repo_name=repo_name), indent=2, default=str
        )

    return json.dumps({"error": f"Unknown resource: {uri}"})


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
