---
name: impact-analysis
description: Blast radius analysis workflow for understanding the impact of code changes
---

# Impact Analysis Workflow

Use this workflow to understand the blast radius of a proposed change before making it, or to assess the risk of changes already made.

## When to Use

- Before refactoring a function, class, or module
- Assessing risk of a proposed change
- Understanding what tests need to run after a change
- Reviewing a PR for hidden side effects
- Planning a migration or deprecation

## Step-by-Step Workflow

### Step 1: Analyze Impact of Target Symbol

Run impact analysis on the symbol you plan to change:

```
impact(target="src/models/User.ts::User", repo="my-app", direction="both")
```

- `direction="downstream"` -- what depends on this symbol (what could break)
- `direction="upstream"` -- what this symbol depends on (what feeds into it)
- `direction="both"` -- full picture (default)

### Step 2: Review Depth Groups

Impact results are organized by depth from the target:

- **Depth 1** -- Direct dependents. These are most likely to break.
- **Depth 2** -- Second-order dependents. May need testing.
- **Depth 3+** -- Transitive dependents. Monitor for unexpected effects.

For each affected symbol, you'll see:
- Symbol name and file location
- The relationship type (CALLS, IMPORTS, EXTENDS, etc.)
- Which processes it participates in

### Step 3: Map Git Changes to Symbols

For changes already made (or in a PR), use `detect_changes` to map file diffs to affected symbols:

```
detect_changes(repo="my-app")
detect_changes(repo="my-app", ref="main")
detect_changes(repo="my-app", ref="main", paths=["src/models/"])
```

This returns:
- Symbols that were directly modified
- Symbols that depend on the modified ones
- Processes affected by the changes

### Step 4: Assess Risk Level

Use this risk table to classify the change:

| Risk Level | Criteria | Action |
|------------|----------|--------|
| **CRITICAL** | >= 30 direct dependents OR >= 5 affected processes | Requires careful planning, phased rollout, and comprehensive testing |
| **HIGH** | >= 15 direct dependents OR >= 3 affected processes | Needs thorough review, dedicated test pass, and stakeholder notification |
| **MEDIUM** | >= 5 direct dependents | Standard review and testing, verify affected paths |
| **LOW** | < 5 direct dependents | Normal review process |

### Step 5: Plan the Change

Based on the analysis:

1. **Identify all direct dependents** that need updating
2. **Check process coverage** -- are the affected processes tested?
3. **Look for interface contracts** -- EXTENDS and IMPLEMENTS edges indicate API contracts that must be preserved
4. **Consider community boundaries** -- changes that cross community boundaries are riskier
5. **Plan test scope** -- ensure tests cover all affected processes

## Common Patterns

### Safe Refactoring Check

```
# Check blast radius
impact(target="src/utils/format.ts::formatCurrency", repo="my-app")

# If LOW risk, proceed with confidence
# If MEDIUM+, get more details on critical paths
context(symbol="src/checkout/payment.ts::processPayment", repo="my-app")
```

### PR Risk Assessment

```
# Map the PR's changes to symbols
detect_changes(repo="my-app", ref="main")

# For each high-impact changed symbol, check blast radius
impact(target="src/models/Order.ts::Order", repo="my-app", direction="downstream")
```

### Migration Planning

```
# Find everything that depends on the deprecated symbol
impact(target="src/legacy/api.ts::LegacyClient", repo="my-app", direction="downstream")

# Check each depth level to plan migration phases
# Phase 1: Depth 1 (direct dependents)
# Phase 2: Depth 2 (secondary dependents)
# etc.
```

### Rename Safety Check

```
# Preview the rename
rename(symbol="src/utils.ts::oldName", new_name="newName", repo="my-app", dry_run=true)

# Cross-reference with impact analysis
impact(target="src/utils.ts::oldName", repo="my-app", direction="downstream")
```

## Tips

- Always check **both directions** for a complete picture before major refactors.
- Pay special attention to **EXTENDS** and **IMPLEMENTS** edges -- these represent contracts.
- High **process count** is often more concerning than high **dependent count**, since processes represent user-visible flows.
- Use `detect_changes` early in code review to quickly identify the true scope of a PR.
- Combine with `context` to understand why specific dependencies exist before deciding to break them.
