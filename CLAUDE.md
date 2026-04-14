# Project Guidelines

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
