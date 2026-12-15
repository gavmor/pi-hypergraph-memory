---
description: Author an initial HarnessKG kg_spec.json from train.jsonl (Listing D.2)
argument-hint: "<dataset> <n_train> [executor_model] [emphasis]"
---

Load `/skill:harnesskg-builder`.

You are building a hyper-knowledge-graph guide that will be injected as the ONLY memory a weaker classifier model (${3:-frozen-executor}) gets when it labels unseen $1 items.

Working directory holds:

- `train.jsonl`: $2 labelled training items, one JSON per line: `{"index", "text", "label"}`.
- `labels.txt`: label inventory and task notes.

Emphasis for this build: ${4:-balanced coverage of every label}.

Read ALL of `train.jsonl`. Then author `kg_spec.json` following the schema and design rules in your skill instructions. Give each label discriminative cues, add a `distinguish` rule for each confusable pair, and choose a coverage-preserving set of exemplar indices. Ground every cue in the training text. Stay within the hard caps in your schema reference (at most 12 cues and 8 `distinguish` rules per label, at most 12 global `rules`); anything over a cap is silently dropped. Write ONLY `kg_spec.json`.
