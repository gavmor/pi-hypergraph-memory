# pi-hypergraph-memory

HarnessKG as a zero-runtime-dependency [Pi](https://github.com/earendil-works/pi) package: a deterministic, Pi-agnostic hypergraph-memory kernel (`src/core/`) plus a thin Pi adapter (`extensions/`, `skills/`, `prompts/`).

## Layout

| Path | Role |
|---|---|
| `src/core/types.ts` | Spec σ, graph G, eval/search types, and the single `DEFAULTS` table (Tables C.2–C.4, §3.4) |
| `src/core/normalize.ts` | Caps, closed-label canonicalization, content hash |
| `src/core/compiler.ts` | Deterministic Γ(σ, D_tr) → hypergraph |
| `src/core/similarity.ts` | Shared affix stripping; IDF word/3-gram overlap (Eq. C.1) |
| `src/core/retriever.ts` | Density gate, 2-hop BFS, boundary cases (Alg. C.1, Eq. C.2); `hypergraph` / `flat` / `binarized` modes |
| `src/core/renderer.ts` | 9,000-char greedy whole-block renderer |
| `src/core/crossover.ts` | Zero-LLM label-block recombination |
| `src/core/search.ts` | F0/V_sel folds, rung ladder, shrunk-mean ranking (Alg. C.2) |
| `src/core/executor.ts` | Executor prompt scaffold, JSON parser, scoring |
| `src/core/io.ts` | `node:fs` wrappers (`compileSpec`, `loadGraph`, `retrieveAndRender`) |
| `extensions/harnesskg.ts` | Pi tools, commands, leakage guard, frozen-memory serving |
| `extensions/pi-bridge.ts` | Pi-backed `ExecutorFn` and `BuilderFn` |
| `skills/harnesskg-builder/` | Builder skill + schema/mutation references |
| `prompts/hkg-*.md` | `/hkg-build`, `/hkg-mutate`, `/hkg-compress` |

`src/core` has no Pi imports; the Pi packages are `peerDependencies` (`*`) and dev-only for typechecking.

## Use

```bash
pi -e ./                       # load without touching settings; /reload after edits
```

| Command / tool | Purpose |
|---|---|
| `harnesskg_compile`, `harnesskg_render` | Compile `kg_spec.json` + `train.jsonl` → `graph.json`; render memory for a query |
| `/hkg-freeze <graph.json>` | Serve the frozen graph: each user prompt gets retrieved memory appended to the system prompt |
| `/hkg-unfreeze` | Detach it |
| `/hkg-lock <path>...` / `/hkg-unlock` | Block `read`/`edit`/`write`/`grep`/`find`/`ls`/`bash` access to V_sel and test paths |
| `/hkg-evolve <config.json>` | Run the evolutionary search (locks `valPath`/`testPath` for the run) |
| `/hkg-build`, `/hkg-mutate`, `/hkg-compress` | Builder prompts (also used headlessly by `/hkg-evolve`) |

### `/hkg-evolve` config

Relative paths resolve against the config file.

```json
{
  "trainPath": "train.jsonl",
  "valPath": "val.jsonl",
  "testPath": "test.jsonl",
  "labelsPath": "labels.txt",
  "outDir": "out",
  "dataset": "s2d",
  "executorModel": "anthropic/claude-3-5-haiku-latest",
  "builderModel": "anthropic/claude-sonnet-4-5",
  "taskFamily": "discriminative",
  "search": { "seed": 0, "multiLabel": false, "mode": "hypergraph" }
}
```

Data files are JSONL: `{"index"?, "text", "label"}` (`label` may be a string array). `labels.txt` has one label per line (`#` comments allowed). The run writes `kg_spec.json`, `graph.json`, `search_result.json` to `outDir`.

Builder turns are headless `pi -p` runs in a staged workspace holding only `train.jsonl`, `labels.txt`, and (for mutation) the parent spec plus F0 failures, so V_sel is unreachable by construction. The executor is called directly at temperature 0, independent of the interactive session.

### Inference-only consumers

```json
{ "packages": [{ "source": "git:github.com/gavmor/pi-hypergraph-memory", "skills": [], "prompts": [] }] }
```

## Development

```bash
bun install
bun run typecheck
bun test
```

## Reconstructed details

The design brief fixes the constants, invariants, and file layout. Where it did not give the paper's exact text, this implementation chose:
the executor prompt wording (Listing D.1 shape), the prompt-template wording (Listings D.2/D.3), the Eq. C.2 qualifier weight `confidence·(1+ln frequency)/(1+age)`, kNN-style label voting from seeds, the boundary-case definition (best unused exemplar of a confusable label), and the search's pool size (4), rung structure, and stale-generation stop. All are isolated to one function or constant each.
