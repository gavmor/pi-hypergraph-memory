# Mutation menus

Pick the menu matching the task family named in the invoking prompt. Inspect `failures.json` (F0 failures only: `index`, `text`, `gold`, `predicted`, `reasoning`) and `confusion_summary.txt` (`count x gold -> predicted`). Each variant should apply a *different* move from the menu; do not stack every move in one variant.

Every edit must stay grounded in `train.jsonl`. Failures show where the current memory is wrong; they are evidence about *which* training-supported distinction is missing, not new facts to memorize.

## Discriminative (closed-label classification)

1. **Sharpen a cue**: replace a generic cue with the training-text feature that actually separates the confused labels.
2. **Add a `distinguish` rule** for the most frequent `gold -> predicted` pair that lacks one; name the deciding difference.
3. **Rewrite a failing rule**: if a rule exists for the pair but the executor still confuses it, state it as an observable test, not a description.
4. **Swap exemplars**: replace a redundant exemplar with a boundary case for a confused pair (use indices from `train.jsonl`).
5. **Prune**: delete cues that appear under several labels and so do not discriminate.

## Generative (free-form or open-vocabulary answers)

1. **Anchor the output format**: add a global rule fixing answer form, vocabulary, and level of detail seen in training labels.
2. **Add contrastive cues** for answers the executor over- or under-specifies.
3. **Swap exemplars** toward cases whose gold answers show the expected specificity.
4. **Prune** cues that push the executor toward verbose or off-format answers.

## LawBench-style (multi-label, closed-but-large catalogs)

1. **Per-label trigger cues**: add the statutory-element phrase from training text that triggers the label; keep it short.
2. **Co-occurrence rule**: when failures omit a label that routinely accompanies another, add a global rule stating the pairing as seen in training.
3. **Over-prediction rule**: when failures add a spurious label, add a `distinguish` rule naming the element that is missing.
4. **Conservative definitions**: for catalog labels absent from `train.jsonl`, add at most one cautious definition cue; never invent cues from outside the data.
5. **Coverage**: keep every label that appears in training represented by at least one cue or exemplar within the budget.
