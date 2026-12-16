---
name: harnesskg-builder
description: Author, mutate, or compress HarnessKG hypergraph memory specifications (kg_spec.json) from labeled training data and F0 failure packs. Use when building or evolving external graph memory for a frozen classifier.
---

# HarnessKG Memory Builder

Read `references/spec-schema.md` before writing any specification. For mutations, also read `references/mutation-menus.md`.

## Core Authoring Rules

1. Ground every cue in `train.jsonl`. Never invent surface features absent from the training text (on open/under-covered closed catalogs like legal charges, only add conservative definitions for labels absent from `train.jsonl`).
2. Write **discriminative** cues that separate labels, not generic descriptions.
3. For every pair of confusable labels, add a `distinguish` rule naming the deciding difference (compiled into `confusion_cluster` hyperedges).
4. Select coverage-preserving `exemplars` indices from `train.jsonl` (every label represented; prioritize prototypical and boundary cases).
5. Respect the ~9,000-character downstream render budget: sharpen and replace rather than accumulating redundant lines.
6. Never inspect validation selection folds (`val_sel`) or held-out test sets.
7. Row indices belong only in `exemplars`. Never cite `train.jsonl` indices (e.g. "see items 24, 27") inside `cues`, `distinguish`, or `rules` text: they are meaningless to the classifier and waste rendered characters.

## Working directory contract

The workspace you are given contains only the files you may use:

- `train.jsonl` — `{"index", "text", "label"}` per line (`label` may be a list for multi-label tasks).
- `labels.txt` — the closed label inventory, one label per line.
- Mutation/compression only: `kg_spec.json` (the parent), `failures.json`, `confusion_summary.txt`.

Write only the output files the invoking prompt names. Do not search outside the workspace.
