"""Markdown formatters for MCP tool and resource responses."""

from __future__ import annotations


def format_query_result(data: dict) -> str:
    """Format query() output as markdown."""
    lines: list[str] = ["## Search Results\n"]

    processes = data.get("processes", [])
    if processes:
        lines.append("### By Process\n")
        for proc in processes:
            matched = proc.get("matched_symbols", [])
            lines.append(
                f"**{proc['process_name']}** "
                f"(type: {proc.get('process_type', 'unknown')}, "
                f"steps: {proc.get('step_count', '?')}, "
                f"matched: {len(matched)})"
            )
            for sym_name in matched:
                lines.append(f"  - `{sym_name}`")
            lines.append("")

    ungrouped = data.get("symbols", [])
    if ungrouped:
        lines.append("### Ungrouped Symbols\n")
        for sym in ungrouped:
            lines.append(
                f"- `{sym.get('name', sym['node_id'])}` "
                f"({sym.get('label', '?')}) "
                f"score={sym.get('rrf_score', 0):.2f}"
            )
        lines.append("")

    hint = data.get("hint", "")
    if hint:
        lines.append(f"> **Next step:** {hint}")

    return "\n".join(lines)


def format_context_result(data: dict) -> str:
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

    _format_edges_section(lines, data.get("incoming", {}), "Incoming Relationships")
    _format_edges_section(lines, data.get("outgoing", {}), "Outgoing Relationships")

    processes = data.get("processes", [])
    if processes:
        lines.append("\n### Process Participation\n")
        for p in processes:
            lines.append(f"- **{p['process_name']}** (step {p.get('step', '?')})")

    hint = data.get("hint", "")
    if hint:
        lines.append(f"\n> **Next step:** {hint}")

    return "\n".join(lines)


def format_impact_result(data: dict) -> str:
    """Format impact() output as markdown."""
    if "error" in data:
        return f"**Error:** {data['error']}"

    target = data.get("target", {})
    lines: list[str] = [
        f"## Impact Analysis: `{target.get('name', '?')}`\n",
        f"- **Risk:** {data.get('risk', '?')}",
        f"- **Direct dependents:** {data.get('direct_count', 0)}",
        f"- **Total affected:** {data.get('total_affected', 0)}",
    ]

    procs = data.get("affected_processes", [])
    if procs:
        proc_names = [p["process_name"] for p in procs]
        lines.append(f"- **Affected Processes:** {', '.join(proc_names)}")

    by_depth = data.get("depth_groups", {})
    if by_depth:
        lines.append("\n### Affected Symbols by Depth\n")
        for depth_str, syms in sorted(by_depth.items(), key=lambda x: int(x[0])):
            lines.append(f"**Depth {depth_str}** ({len(syms)} symbols)")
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


def format_changes_result(data: dict) -> str:
    """Format detect_changes() output as markdown."""
    if "error" in data:
        return f"**Error:** {data['error']}"

    lines: list[str] = [
        "## Detected Changes\n",
        f"- **Scope:** {data.get('scope', '?')}",
        f"- **Affected symbols:** {len(data.get('affected_symbols', []))}",
        f"- **Affected files:** {len(data.get('affected_files', []))}",
    ]

    procs = data.get("affected_processes", [])
    if procs:
        proc_names = [p["process_name"] for p in procs]
        lines.append(f"- **Affected processes:** {', '.join(proc_names)}")

    symbols = data.get("affected_symbols", [])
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


def format_rename_result(data: dict) -> str:
    """Format rename() output as markdown."""
    if "error" in data:
        return f"**Error:** {data['error']}"

    sym = data.get("symbol", {})
    sym_name = sym.get("name", "?") if isinstance(sym, dict) else str(sym)
    lines: list[str] = [
        f"## Rename Plan: `{sym_name}` -> `{data.get('new_name', '?')}`\n",
        f"- **Dry run:** {data.get('dry_run', True)}",
        f"- **Total edits:** {data.get('edit_count', 0)}",
    ]

    edits = data.get("edits", [])
    if edits:
        lines.append("\n### Edits\n")
        for e in edits:
            lines.append(
                f"- `{e.get('file_path', '?')}` line {e.get('line', '?')}: "
                f"`{e.get('old_text', '')}` -> `{e.get('new_text', '')}` "
                f"(confidence={e.get('confidence', 0):.1f}, "
                f"kind={e.get('kind', '?')})"
            )

    lines.append(
        "\n> **Next step:** Review the edits above and apply them to your codebase."
    )

    return "\n".join(lines)


def format_repos_result(data: list[dict]) -> str:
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


def format_clusters_result(data: list[dict]) -> str:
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


# ── Private helpers ──────────────────────────────────────────────────


def _format_edges_section(
    lines: list[str], edges_by_type: dict, title: str
) -> None:
    """Append an incoming/outgoing relationships section to *lines*."""
    if not edges_by_type:
        return
    lines.append(f"\n### {title}\n")
    for edge_type, entries in edges_by_type.items():
        lines.append(f"**{edge_type}:**")
        for e in entries:
            lines.append(
                f"  - `{e['name']}` ({e['label']}) "
                f"in `{e.get('file_path', '?')}` "
                f"confidence={e.get('confidence', 1.0):.1f}"
            )
