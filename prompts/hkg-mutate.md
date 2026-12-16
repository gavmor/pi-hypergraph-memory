---
description: Mutate a HarnessKG kg_spec.json using F0 failures (Listing D.3)
argument-hint: "[task_family: discriminative|generative|lawbench] [n_variants]"
---

Load `/skill:harnesskg-builder`.

The current memory guide for a frozen classifier is `kg_spec.json`. It still fails on some held-in checks. Improve it.

Working directory holds:

- `kg_spec.json`: the current (parent) specification.
- `failures.json`: F0 failures only, each `{"index", "text", "gold", "predicted", "reasoning"}`.
- `confusion_summary.txt`: failure counts as `count x gold -> predicted`.
- `train.jsonl` and `labels.txt`: the only source of truth for cues and exemplars.

Task family: ${1:-discriminative}. Read `references/mutation-menus.md` and use the menu for that family.

Read the parent, the failures, and the confusion summary. Diagnose why the guide misleads the classifier, then write exactly ${2:-3} variant specification file(s), `kg_spec_variant_1.json` through `kg_spec_variant_${2:-3}.json`. When that is more than one file, each must apply a different move from the menu; when it is one, apply the single most promising move. Every variant must be a complete specification that keeps the ~9,000-character render budget and the hard caps in `references/spec-schema.md`: at most 12 cues and 8 `distinguish` rules per label, at most 12 global `rules`. Anything over a cap is silently dropped from the END of the list, so to add a rule or cue, replace the weakest existing one instead of appending. Ground every change in `train.jsonl`; never copy facts from failures.json that the training text does not support. Never quote or paraphrase a specific item from `failures.json` in a cue or rule: generalize failure patterns into class-level distinctions that `train.jsonl` supports, because a rule patched for one item wastes a rendered slot and overfits. Write ONLY those files.
