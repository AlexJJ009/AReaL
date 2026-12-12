---
name: translate-doc-zh
description: 'Translate English documentation to Chinese. Usage: /translate-doc-zh docs/en/path/to/file.md'
argument-hint: <path-to-en-doc>
---

# Document Translation (EN → ZH)

Translate an English document under `docs/en/` to `docs/zh/` using the canonical
`translate-doc-zh` skill.

## Usage

```
/translate-doc-zh $ARGUMENTS
```

## Document Preview

!`if [ -f "$ARGUMENTS" ]; then echo "File: $ARGUMENTS"; echo ""; head -50 "$ARGUMENTS"; else echo "ERROR: File not found: $ARGUMENTS"; echo "Please provide a valid path to an English document in docs/en/"; fi`

## Workflow

Read `.agents/skills/translate-doc-zh/SKILL.md` and follow its path validation,
incremental vs. full translation workflow, terminology rules, and error handling for
`$ARGUMENTS`.
