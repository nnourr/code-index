---
name: explore-code
description: Workflow for exploring and understanding unfamiliar codebases using the knowledge graph
---

# Explore Codebase Workflow

Use this workflow when you need to understand unfamiliar code, trace execution flows, or discover how features are implemented.

## When to Use

- Understanding a new or unfamiliar codebase
- Tracing how a feature works end-to-end
- Finding where specific logic lives
- Understanding the architecture and module boundaries
- Onboarding to a project

## Step-by-Step Workflow

### Step 1: Discover Available Repositories

Start by listing what's been indexed:

```
list_repos()
```

This shows all repositories that have been analyzed and are available for querying.

### Step 2: Read Repository Context

Get the high-level overview of the repository:

```
Read resource: code-index://repos/{name}/context
```

This returns:
- Directory structure and key modules
- Entry points and main files
- Detected architectural patterns
- Technology stack signals

### Step 3: Query with Natural Language

Ask questions about the codebase in plain English:

```
query("how does user authentication work", repo="my-app")
query("where are database migrations defined", repo="my-app")
query("what happens when a payment is processed", repo="my-app")
```

Results are grouped by detected processes/flows, making it easy to see how symbols relate to each other.

### Step 4: Dive into Specific Symbols

When you find interesting symbols in the query results, get full context:

```
context(symbol="src/auth/session.ts::SessionManager", repo="my-app")
```

This reveals:
- The symbol's signature and documentation
- What it calls (callees)
- What calls it (callers)
- Which processes it participates in
- Its community/cluster membership

### Step 5: Trace Business Processes

Read process details to understand end-to-end flows:

```
Read resource: code-index://repos/{name}/processes
Read resource: code-index://repos/{name}/processes/{process}
```

Processes represent traced execution flows like "user login", "order checkout", or "data sync". Each process lists its steps in order with the symbols involved.

### Step 6: Explore Clusters

View community groupings to understand module boundaries:

```
get_clusters(repo="my-app")
Read resource: code-index://repos/{name}/clusters
```

Communities are auto-detected groups of tightly coupled symbols. They often correspond to features, modules, or bounded contexts.

## Tips

- **Start broad, then narrow down.** Begin with repository context, then query, then dive into specific symbols.
- **Use process traces** to understand how data flows through the system rather than reading code file-by-file.
- **Cluster membership** reveals hidden coupling -- symbols in the same community change together frequently.
- **Combine with file reading** -- once you know which files matter, read the actual source code for full details.
- **Iterate on queries** -- if the first query doesn't find what you need, rephrase or add more context about what you're looking for.

## Example Session

```
# 1. What repos are indexed?
list_repos()

# 2. Get overview of the backend
Read resource: code-index://repos/backend/context

# 3. How does caching work?
query("caching strategy and cache invalidation", repo="backend")

# 4. Dive into the cache module
context(symbol="src/cache/redis.py::RedisCache", repo="backend")

# 5. See the full caching flow
Read resource: code-index://repos/backend/processes/cache-invalidation

# 6. What else is tightly coupled with caching?
get_clusters(repo="backend")
```
