---
name: debug-code
description: Bug tracing workflow using the code-index knowledge graph
---

# Debug Code

Trace bugs and unexpected behavior through the codebase using the knowledge graph.

## Workflow

1. **Search for the symptom** -- Use `query` with a natural language description of the bug
   ```
   query(query: "TypeError in user authentication", goal: "find the source of the error")
   ```

2. **Inspect suspects** -- Use `context` on each candidate symbol
   ```
   context(name: "authenticate_user", include_content: true)
   ```

3. **Trace execution flows** -- Follow process chains to understand how data flows
   - Check callers: who calls this function?
   - Check callees: what does this function call?
   - Follow the process steps to see the full execution path

4. **Check blast radius** -- Use `impact` to see what else might be affected
   ```
   impact(target: "authenticate_user", direction: "downstream")
   ```

5. **Map to recent changes** -- Use `detect_changes` to correlate with git history
   ```
   detect_changes(scope: "HEAD~5..HEAD")
   ```

## Debugging Patterns

| Pattern | Search Strategy | Key Tool |
|---------|----------------|----------|
| Null reference | Search for the variable/field name | `context` to find assignments |
| Infinite loop | Search for the loop function | `context` to check callers/callees |
| Race condition | Search for shared state | `impact` to find concurrent accessors |
| Memory leak | Search for allocation patterns | `context` to find lifecycle methods |
| Wrong output | Search for the output function | Process trace to follow data transforms |
| Import error | Search for the module name | `context` to check import edges |

## Tips

- Start broad with `query`, then narrow with `context`
- Use process traces to follow data flow, not just call flow
- Check community membership to find related code that might have the same bug
- Use `detect_changes` to see if the bug correlates with recent modifications
- When the bug spans modules, use `impact` with `direction: "upstream"` to trace back to the root cause
