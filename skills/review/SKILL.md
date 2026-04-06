---
name: review
description: Code review workflow using dependency tracing to assess PR risk and coverage
---

# Review

Use the knowledge graph to assess PR risk, find hidden side effects, and verify test coverage.

## PR Review Workflow

1. **Map changes to symbols:**
   ```
   diff_analysis(diff_spec="main")
   ```

2. **For each high-impact symbol, trace dependencies:**
   ```
   trace_dependencies(target="OrderService", dependents=true)
   ```

3. **Check module boundaries:**
   ```
   explore_structure()
   ```
   Changes crossing module boundaries deserve extra scrutiny.

4. **Verify test coverage** -- for each affected flow:
   ```
   trace_dependencies(target="OrderService", dependents=true, include_tests=true)
   ```

## Risk Checklist

- [ ] All direct dependents (depth 1) have been considered
- [ ] Affected execution flows have test coverage
- [ ] No EXTENDS/IMPLEMENTS contracts broken without updating implementors
- [ ] Cross-module changes reviewed by owning teams
- [ ] Risk score reviewed (>= 20 = needs extra attention)

## Rename Safety

Before renaming a symbol:

```
# Preview all locations that would change
rename(symbol_name="oldName", new_name="newName", dry_run=true)

# Cross-reference with dependency trace
trace_dependencies(target="oldName", dependents=true)
```
