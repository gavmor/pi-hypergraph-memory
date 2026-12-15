---
description: Compress a zero-failure HarnessKG kg_spec.json by 10/20/30% without losing accuracy
argument-hint: "[pct ...]  (default: 10 20 30)"
---
Load `/skill:harnesskg-builder`.

`kg_spec.json` currently produces zero failures on the held-in checks. Make it shorter without changing what it gets right.

Working directory holds `kg_spec.json` (the parent), `train.jsonl`, and `labels.txt`.

For each requested reduction in ${@:-10 20 30} (percent of rendered context), write a complete specification that renders that much shorter: `kg_spec_compressed_<pct>.json` (for example `kg_spec_compressed_10.json`). Shorten by deleting redundant or non-discriminative cues, merging overlapping `distinguish` rules, and dropping exemplars whose label stays covered by another. Do NOT add new content, and keep every `distinguish` rule that separates a pair the parent handles correctly. Write ONLY those files.
