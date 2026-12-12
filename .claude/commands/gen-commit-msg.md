---
name: gen-commit-msg
description: Generate intelligent commit messages based on staged changes. Invoke with /gen-commit-msg.
---

# Generate Commit Message

Generate a Conventional Commits message from staged changes using the canonical
`commit-conventions` skill.

## Usage

```
/gen-commit-msg [--amend] [--scope <scope>]
```

**Arguments:**

- `--amend`: Amend the previous commit instead of creating a new one
- `--scope <scope>`: Override inferred scope (e.g., `workflow`, `engine`)

## Workflow

1. Read `.agents/skills/commit-conventions/SKILL.md` (single source of truth for commit
   types, scope inference, format rules, and examples).
1. Inspect staged changes and recent history:
   ```bash
   git diff --cached --name-only
   git diff --cached
   git log --oneline -5
   ```
1. Draft the commit message following `commit-conventions` (honoring `--scope` if
   passed).
1. Show the preview and ask the user to confirm before running `git commit` (or
   `git commit --amend` if `--amend` was passed).
