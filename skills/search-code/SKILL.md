---
name: search-code
description: Semantic search workflow for finding code using natural language queries
---

# Semantic Code Search Workflow

Use this workflow when you need to find specific code, symbols, or patterns using natural language rather than exact text matching.

## When to Use

- Finding code by describing what it does, not what it's named
- Locating implementations of a concept (e.g., "rate limiting", "retry logic")
- Discovering all code related to a feature area
- Finding examples of a pattern in the codebase

## Step-by-Step Workflow

### Step 1: Query with Natural Language

Use the `query` tool with a descriptive natural language question:

```
query("retry logic with exponential backoff", repo="my-app")
```

For better results, provide context about your task:

```
query(
  "error handling and recovery",
  repo="my-app",
  task_context="I'm adding a new API endpoint and need to follow existing error handling patterns",
  goal="find the standard error handling approach used in this codebase"
)
```

### Step 2: Review Process-Grouped Results

Query results are grouped by the business processes they participate in. This helps you understand not just where code lives, but how it fits into larger flows.

For each result, note:
- **Symbol name and location** -- where the code lives
- **Process membership** -- what flows this symbol is part of
- **Relevance score** -- how closely it matches your query

### Step 3: Get Context on Key Symbols

For the most relevant results, retrieve full context:

```
context(symbol="src/http/client.ts::retryWithBackoff", repo="my-app")
```

This shows:
- Full signature and documentation
- Callers and callees
- Related symbols in the same community
- Process participation

### Step 4: Broaden or Narrow the Search

If results are too broad:
- Add more specific terms to your query
- Scope to specific directories using symbol paths in follow-up context calls

If results are too narrow:
- Use more general terms
- Remove qualifiers
- Try synonyms (e.g., "cache" vs "memoize", "auth" vs "authentication" vs "login")

## Search Tips

| Tip | Example |
|-----|---------|
| Use `task_context` to describe your current work | `task_context="building a new webhook handler"` |
| Use `goal` to describe what you want to achieve | `goal="understand the retry strategy"` |
| Search for concepts, not variable names | `"database connection pooling"` not `"dbPool"` |
| Include the domain language | `"order fulfillment"` not just `"processing"` |
| Ask questions naturally | `"how are background jobs scheduled and executed"` |
| Search for patterns | `"singleton pattern"`, `"factory methods"`, `"middleware chain"` |

## Semantic Search vs. Text Search

| Use Semantic Search (query tool) | Use Text Search (grep/ripgrep) |
|----------------------------------|-------------------------------|
| You know what code does, not its name | You know the exact string/identifier |
| Finding implementations of a concept | Finding all usages of a known symbol |
| Exploring a feature area | Counting occurrences |
| Understanding architecture | Finding TODO/FIXME comments |

## Example Session

```
# Find how emails are sent
query("email sending and templating", repo="my-app")

# Get details on the email service
context(symbol="src/services/email.ts::EmailService", repo="my-app")

# Find related notification code
query(
  "user notifications",
  repo="my-app",
  task_context="I found the email service, now looking for other notification channels",
  goal="understand the full notification system"
)

# Check a specific notification handler
context(symbol="src/notifications/push.ts::sendPushNotification", repo="my-app")
```
