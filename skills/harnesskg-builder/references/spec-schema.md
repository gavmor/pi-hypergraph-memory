# kg_spec.json schema (Table C.2)

```json
{
  "labels": {
    "<label from labels.txt>": {
      "cues": ["short discriminative phrase grounded in train.jsonl"],
      "distinguish": [
        { "against": "<another label>", "rule": "the deciding difference" }
      ]
    }
  },
  "exemplars": [3, 17, 42],
  "rules": ["global rule that applies across labels"]
}
```

## Caps (enforced by the compiler; excess is truncated or dropped)

| Field | Cap |
|---|---|
| `cues` per label | 12, each ≤ 200 chars |
| `distinguish` per label | 8, each `rule` ≤ 300 chars |
| `rules` (global) | 12 stored, 8 rendered, each ≤ 300 chars |
| rendered context | ~9,000 chars total; diagnostic guide ≤ 4,500 |

## Semantics

- **Label names** are matched case-insensitively against `labels.txt`, then by containment. Names that match nothing are dropped, so copy labels verbatim.
- **`against`** must also be a `labels.txt` label different from the owner. Each entry becomes a `confusion_cluster` hyperedge `[label, against, rule]`.
- **`exemplars`** are the `index` values from `train.jsonl`. The compiler attaches each to its *recorded* training label; any label you imply is ignored. Unknown indices are dropped.
- **`rules`** are cross-label lessons rendered under "Key discriminative rules:".
- Output must be a single JSON object; no comments, no trailing commas.

## `labels.txt`

One label per line. Blank lines and lines starting with `#` are ignored.
