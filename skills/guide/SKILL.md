---
name: guide
description: Tool reference guide for all code-index MCP tools, resources, and graph schema
---

# Code-Index Tool Reference Guide

## MCP Tools

### 1. `query`
Search the knowledge graph using natural language. Returns symbols, files, and processes matching the query.

**Parameters:**
- `query` (string, required) — Natural language search query
- `repo` (string, optional) — Repository name to scope the search
- `task_context` (string, optional) — Additional context about the current task
- `goal` (string, optional) — What the user is trying to accomplish

**Example:**
```
query("authentication middleware", repo="my-app")
query("how are database connections pooled", goal="optimize connection handling")
```

### 2. `context`
Retrieve detailed context for a specific symbol, including its relationships, callers, callees, and containing processes.

**Parameters:**
- `symbol` (string, required) — Fully qualified symbol name
- `repo` (string, required) — Repository name

**Example:**
```
context(symbol="src/auth/middleware.ts::validateToken", repo="my-app")
context(symbol="pkg/db/pool.go::Pool.Get", repo="backend")
```

### 3. `impact`
Analyze the blast radius of changing a symbol. Returns upstream and downstream dependencies grouped by depth.

**Parameters:**
- `target` (string, required) — Symbol to analyze
- `repo` (string, required) — Repository name
- `direction` (string, optional) — `"upstream"`, `"downstream"`, or `"both"` (default: `"both"`)
- `max_depth` (int, optional) — Maximum traversal depth (default: 5)

**Example:**
```
impact(target="src/models/User.ts::User", repo="my-app", direction="downstream")
impact(target="lib/cache.py::Cache.invalidate", repo="backend", max_depth=3)
```

### 4. `detect_changes`
Map git diff output to affected symbols and their dependencies. Useful for understanding what a set of file changes actually impacts.

**Parameters:**
- `repo` (string, required) — Repository name
- `ref` (string, optional) — Git ref to diff against (default: `"HEAD"`)
- `paths` (list[string], optional) — Specific file paths to check

**Example:**
```
detect_changes(repo="my-app")
detect_changes(repo="my-app", ref="main", paths=["src/auth/"])
```

### 5. `rename`
Preview or execute a symbol rename across the codebase, showing all locations that would change.

**Parameters:**
- `symbol` (string, required) — Current symbol name
- `new_name` (string, required) — New name for the symbol
- `repo` (string, required) — Repository name
- `dry_run` (bool, optional) — Preview only, don't apply (default: true)

**Example:**
```
rename(symbol="src/utils.ts::formatDate", new_name="formatDateTime", repo="my-app", dry_run=true)
```

### 6. `list_repos`
List all indexed repositories.

**Parameters:** None

**Example:**
```
list_repos()
```

### 7. `get_clusters`
Retrieve community/cluster information for a repository. Communities are automatically detected groups of tightly coupled symbols.

**Parameters:**
- `repo` (string, required) — Repository name

**Example:**
```
get_clusters(repo="my-app")
```

---

## Resource URIs

Resources are read-only data endpoints accessed via MCP resource protocol.

| URI | Description |
|-----|-------------|
| `code-index://repos` | List all indexed repositories |
| `code-index://repos/{name}/context` | High-level repository context: structure, key modules, entry points |
| `code-index://repos/{name}/clusters` | Community/cluster breakdown with member symbols |
| `code-index://repos/{name}/processes` | List of detected business processes / execution flows |
| `code-index://repos/{name}/processes/{process}` | Detailed steps and symbols for a specific process |
| `code-index://repos/{name}/symbols/{name}` | Full symbol details: signature, relationships, location |
| `code-index://repos/{name}/stats` | Index statistics: node/edge counts, last indexed time |

---

## Graph Schema

### Node Types

| Node Type | Description |
|-----------|-------------|
| **File** | Source file in the repository |
| **Folder** | Directory in the repository |
| **Function** | Standalone function or top-level procedure |
| **Class** | Class definition |
| **Method** | Method belonging to a class |
| **Interface** | Interface or protocol definition |
| **Enum** | Enumeration type |
| **Community** | Auto-detected cluster of tightly coupled symbols |
| **Process** | Business process or execution flow traced through the codebase |

### Edge Types

| Edge Type | From | To | Description |
|-----------|------|----|-------------|
| **CONTAINS** | Folder/File/Class | File/Function/Class/Method | Structural containment |
| **CALLS** | Function/Method | Function/Method | Function call relationship |
| **IMPORTS** | File | File/Function/Class | Import/require dependency |
| **EXTENDS** | Class | Class | Class inheritance |
| **IMPLEMENTS** | Class | Interface | Interface implementation |
| **HAS_METHOD** | Class | Method | Class-method ownership |
| **OVERRIDES** | Method | Method | Method override in subclass |
| **MEMBER_OF** | Function/Class/Method | Community | Membership in a detected community |
| **STEP_IN_PROCESS** | Function/Method | Process | Symbol participates as a step in a process |

---

## Quick Reference: Common Query Patterns

```
# Find all API endpoints
query("API route handlers", repo="my-app")

# Understand a module's purpose
context(symbol="src/payments/stripe.ts::StripeClient", repo="my-app")

# Check safety before refactoring
impact(target="src/models/Order.ts::Order", repo="my-app")

# See what a PR touches
detect_changes(repo="my-app", ref="main")

# Preview a rename
rename(symbol="src/utils.ts::oldName", new_name="newName", repo="my-app", dry_run=true)

# Explore repository structure
# Read resource: code-index://repos/my-app/context

# View detected business processes
# Read resource: code-index://repos/my-app/processes
```
