"""Full project setup: index, MCP config, skills, CLAUDE.md."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from code_index import config

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_PACKAGE_ROOT = Path(__file__).resolve().parent
# Skills are bundled inside the package at code_index/skills/*.md
_BUNDLED_SKILLS_DIR = _PACKAGE_ROOT / "skills"


def _code_index_command() -> tuple[str, list[str]]:
    """Return the (command, args) to start the MCP server.

    Prefers the ``code-index`` CLI entry-point (installed by ``uv tool``)
    because Claude Code's sandbox can fail to spawn deep venv Python paths.
    Falls back to invoking the current interpreter with ``-m code_index.server``.
    """
    cli = shutil.which("code-index")
    if cli:
        # Use bare command name so the MCP config stays portable and avoids
        # absolute paths that may be blocked by Claude Code's sandbox.
        return "code-index", ["mcp"]
    return sys.executable, ["-m", "code_index.server"]


# ---------------------------------------------------------------------------
# CLAUDE.md content
# ---------------------------------------------------------------------------

_CLAUDE_MD_SECTION = """\

## Code Index

This project has a **code-index knowledge graph** available via MCP. You MUST use these tools as your primary way to understand and navigate the codebase.

### Mandatory Workflow

**Before reading files or grepping**, always search the knowledge graph first:

1. **`mcp__code-index__search`** — Your first action for ANY code question. Use it to find symbols, understand architecture, and locate relevant code. It handles both exact symbol lookup and semantic natural-language search.
2. **`mcp__code-index__trace_dependencies`** — Before modifying any symbol, trace its dependents to understand impact. Before debugging, trace dependencies to find root causes.
3. **`mcp__code-index__diff_analysis`** — When reviewing changes or understanding what changed recently.
4. **`mcp__code-index__explore_structure`** — To understand module boundaries and overall architecture.
5. **`mcp__code-index__health_check`** — To verify the index is fresh before relying on it.

### Rules

- **Always search the knowledge graph before using Grep/Glob/Read** for code navigation. The graph has richer context: relationships, processes, community clusters.
- **Always trace dependencies before making changes** to understand blast radius.
- **Use `diff_analysis` for code review** instead of manually reading diffs.
- **Use `explore_structure` to orient** when working in an unfamiliar area.
- If the index is stale (health_check shows > 168h), re-index with `code-index analyze --force .`

### Skills

Use the installed skills for guided workflows:
- `/discover` — Explore and understand the codebase architecture
- `/find` — Semantic code search by describing behavior
- `/investigate` — Debug bugs and assess change safety
- `/review` — Code review with dependency-aware risk assessment
- `/setup` — Manage the code-index itself
"""

_CLAUDE_MD_HEADER = "# Project Guidelines\n"


# ---------------------------------------------------------------------------
# Setup steps
# ---------------------------------------------------------------------------


def _print(msg: str) -> None:
    print(f"  [+] {msg}")


def run_setup(
    repo_path: Path,
    *,
    skip_index: bool = False,
    force_index: bool = False,
) -> None:
    """Run the full setup pipeline for a repository."""
    print(f"\nSetting up code-index for: {repo_path}\n")

    # ── 1. Index ──────────────────────────────────────────────────────
    if skip_index:
        _print("Skipping indexing (--skip-index).")
    else:
        _index_repo(repo_path, force=force_index)

    # ── 2. .claude/ directory ─────────────────────────────────────────
    claude_dir = repo_path / ".claude"
    claude_dir.mkdir(exist_ok=True)

    # ── 3. MCP config (lives in repo root, not .claude/) ────────────
    _write_mcp_json(repo_path)

    # ── 4. Settings ──────────────────────────────────────────────────
    _write_settings(claude_dir)

    # ── 5. Skills ────────────────────────────────────────────────────
    _install_skills(claude_dir)

    # ── 6. CLAUDE.md ─────────────────────────────────────────────────
    _write_claude_md(repo_path)

    # ── 7. .gitignore ────────────────────────────────────────────────
    _update_gitignore(repo_path)

    # ── Done ─────────────────────────────────────────────────────────
    print(f"\nSetup complete for: {repo_path}")
    print()
    print("  Installed:")
    print(f"    - Knowledge graph index   .code-index/")
    print(f"    - MCP server config       .mcp.json")
    print(f"    - Claude settings         .claude/settings.local.json")
    print(f"    - Skills                  .claude/skills/")
    print(f"    - Usage guidelines        CLAUDE.md")
    print()
    print("  Start a new Claude Code session in this repo to use it.")


# ---------------------------------------------------------------------------
# Step implementations
# ---------------------------------------------------------------------------


def _index_repo(repo_path: Path, *, force: bool) -> None:
    from code_index.ingestion.pipeline import (
        run_pipeline,
        run_incremental_pipeline,
        PipelineProgress,
    )

    storage_path = repo_path / config.INDEX_DIR_NAME
    db_path = storage_path / config.DB_FILENAME

    def on_progress(progress: PipelineProgress) -> None:
        print(f"    {progress.phase}: {progress.message}")

    if db_path.exists() and not force:
        _print("Existing index found — running incremental update...")
        result = run_incremental_pipeline(
            repo_path, on_progress=on_progress, skip_embeddings=False
        )
    else:
        _print("Indexing repository...")
        result = run_pipeline(
            repo_path, on_progress=on_progress, skip_embeddings=False
        )

    if result.success:
        stats = result.stats
        if stats.get("skipped"):
            _print("No changes detected — index is up to date.")
        else:
            _print(
                f"Index complete in {result.duration_seconds:.1f}s — "
                f"{stats.get('nodes', 0)} nodes, {stats.get('edges', 0)} edges, "
                f"{stats.get('embeddings', 0)} embeddings"
            )
    else:
        print(f"  [x] Indexing failed: {result.error}", file=sys.stderr)
        sys.exit(1)


def _write_mcp_json(repo_dir: Path) -> None:
    mcp_json = repo_dir / ".mcp.json"
    command, args = _code_index_command()

    data = {}
    if mcp_json.exists():
        try:
            data = json.loads(mcp_json.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass

    servers = data.setdefault("mcpServers", {})
    servers["code-index"] = {
        "type": "stdio",
        "command": command,
        "args": args,
    }

    mcp_json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _print(f"MCP config written to .mcp.json")


def _write_settings(claude_dir: Path) -> None:
    settings_path = claude_dir / "settings.local.json"

    data = {}
    if settings_path.exists():
        try:
            data = json.loads(settings_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass

    # Ensure code-index is in enabled servers
    enabled = data.setdefault("enabledMcpjsonServers", [])
    if "code-index" not in enabled:
        enabled.append("code-index")

    # Ensure all tools are allowed
    allow = data.setdefault("permissions", {}).setdefault("allow", [])
    tools = [
        "mcp__code-index__search",
        "mcp__code-index__trace_dependencies",
        "mcp__code-index__diff_analysis",
        "mcp__code-index__rename",
        "mcp__code-index__list_repos",
        "mcp__code-index__explore_structure",
        "mcp__code-index__health_check",
    ]
    for tool in tools:
        if tool not in allow:
            allow.append(tool)

    settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _print("Settings written to .claude/settings.local.json")


def _install_skills(claude_dir: Path) -> None:
    skills_dst = claude_dir / "skills"

    if not _BUNDLED_SKILLS_DIR.is_dir():
        _print("Bundled skills not found — skipping skill installation.")
        return

    # Each bundled skill is a .md file; Claude Code expects skills/<name>/SKILL.md
    skill_files = sorted(_BUNDLED_SKILLS_DIR.glob("*.md"))
    if not skill_files:
        _print("No skill files found — skipping.")
        return

    skills_dst.mkdir(exist_ok=True)
    installed = []
    for skill_file in skill_files:
        name = skill_file.stem  # e.g. "discover"
        dest_dir = skills_dst / name
        dest_dir.mkdir(exist_ok=True)
        shutil.copy2(skill_file, dest_dir / "SKILL.md")
        installed.append(name)

    _print(f"Installed skills: {', '.join(installed)}")


def _write_claude_md(repo_path: Path) -> None:
    claude_md = repo_path / "CLAUDE.md"

    if claude_md.exists():
        content = claude_md.read_text(encoding="utf-8")
        if "## Code Index" in content:
            _print("CLAUDE.md already has a Code Index section — skipping.")
            return
        content = content.rstrip() + "\n" + _CLAUDE_MD_SECTION
        _print("Appended code-index section to existing CLAUDE.md")
    else:
        content = _CLAUDE_MD_HEADER + _CLAUDE_MD_SECTION
        _print("Created CLAUDE.md")

    claude_md.write_text(content, encoding="utf-8")


def _update_gitignore(repo_path: Path) -> None:
    gitignore = repo_path / ".gitignore"

    if gitignore.exists():
        text = gitignore.read_text(encoding="utf-8")
        if ".code-index" in text:
            return
        text = text.rstrip() + "\n.code-index/\n"
    else:
        text = ".code-index/\n"

    gitignore.write_text(text, encoding="utf-8")
    _print("Added .code-index/ to .gitignore")
