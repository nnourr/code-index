---
name: index-codebase
description: Instructions for indexing a codebase into the knowledge graph
---

# Index Codebase

Build or rebuild the code-index knowledge graph for a repository.

## When to Index

- **First time**: Run on any new repository before using search/explore/impact tools
- **After major changes**: Large refactors, branch merges, dependency updates
- **Stale results**: When search results don't match current code
- **Force re-index**: Use `--force` to rebuild from scratch

## CLI Command

```bash
# Index current directory
code-index analyze

# Index a specific path
code-index analyze /path/to/repo

# Force re-index (ignores cache)
code-index analyze --force

# Skip embeddings (faster, but no semantic search)
code-index analyze --no-embeddings

# Verbose output
code-index analyze -v
```

## What Happens During Indexing

1. **File discovery** (0-5%) -- Walk repo, respect .gitignore, filter by supported extensions (.py, .ts, .tsx, .js, .jsx)
2. **AST parsing** (5-25%) -- Parse each file with tree-sitter, extract functions, classes, methods, imports, calls
3. **Import resolution** (25-40%) -- Resolve import statements to actual files in the repo
4. **Call processing** (40-55%) -- Trace function/method calls across files with confidence scoring
5. **Heritage processing** (55-65%) -- Map class inheritance (extends/implements) relationships
6. **Community detection** (65-75%) -- Cluster related code using Leiden algorithm
7. **Process detection** (75-85%) -- Discover execution flows (entry point to terminal)
8. **Database persistence** (85-90%) -- Save graph to SQLite
9. **Embedding generation** (90-100%) -- Generate vector embeddings for semantic search

## Expected Output

```
Indexing /path/to/repo...
  Files discovered: 142
  Nodes created: 1,247
  Edges created: 3,891
  Communities detected: 23
  Processes traced: 45
  Embeddings generated: 892
Done in 12.3s
```

## Other Commands

```bash
# Check index status
code-index status

# List all indexed repos
code-index list

# Clean index data
code-index clean

# Search from CLI
code-index search "authentication flow"

# Start MCP server
code-index mcp
```

## Storage

- Index data stored in `.code-index/` directory within the repo
- Global registry at `~/.code-index/registry.json` tracks all indexed repos
- Safe to delete `.code-index/` and re-index at any time
