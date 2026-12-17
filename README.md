# pi-hypergraph-memory

HarnessKG as a [Pi](https://github.com/earendil-works/pi) package: a deterministic, Pi-agnostic hypergraph-memory kernel (`src/core/`) built on mature npm libraries, plus a thin Pi adapter (`extensions/`, `skills/`, `prompts/`).

## Layout

| Path                        | Role                                                                                                      |
| --------------------------- | --------------------------------------------------------------------------------------------------------- |
| `src/core/types.ts`         | Spec σ, Levi graph G, eval/search types, and the single `DEFAULTS` table (Tables C.2–C.4, §3.4)           |
| `src/core/normalize.ts`     | Caps, closed-label canonicalization, spec hash (`zod`, `json-canonicalize`, `remeda`)                     |
| `src/core/compiler.ts`      | Deterministic Γ(σ, D_tr) → hypergraph as a bipartite incidence graph (`graphology`)                       |
| `src/core/similarity.ts`    | Shared affix stripping; IDF word/3-gram overlap (Eq. C.1) or BM25 (`stopword`, `n-gram`, `minisearch`)    |
| `src/core/retriever.ts`     | Density gate, 2-hop BFS, boundary cases (Alg. C.1, Eq. C.2); `hypergraph` / `flat` / `binarized` modes    |
| `src/core/renderer.ts`      | 9,000-char greedy whole-block renderer                                                                    |
| `src/core/crossover.ts`     | Zero-LLM label-block recombination                                                                        |
| `src/core/search.ts`        | F0/V_sel folds, minibatch screen + fold climb, shrunk-mean ranking, online stream (`pure-rand`, `remeda`) |
| `src/core/executor.ts`      | Executor prompt, JSON repair/parse, scorers, retry + timeout (`jsonrepair`, `cockatiel`)                  |
| `src/core/io.ts`            | `node:fs` wrappers (`compileSpecFile`, `loadFrozen`, `renderFrozen`)                                      |
| `extensions/harnesskg.ts`   | Pi tools, commands, leakage guard, frozen-memory serving                                                  |
| `extensions/pi-bridge.ts`   | Pi-backed `ExecutorFn` and `BuilderFn`                                                                    |
| `skills/harnesskg-builder/` | Builder skill + schema/mutation references                                                                |
| `prompts/hkg-*.md`          | `/hkg-build`, `/hkg-mutate`, `/hkg-compress`                                                              |

Requires Pi (`@earendil-works/pi-coding-agent`) 1.10 or newer; older hosts lack `modelRegistry.complete()` and `/hkg-evolve` stops at start-up with a message saying so. The peer dependency stays `*` because Pi does not install peers for managed packages.

`src/core` has no Pi imports. Runtime libraries are ordinary `dependencies` (Pi installs them with the package); the Pi packages are `peerDependencies` (`*`) and dev-only for typechecking.

## Use

```bash
pi -e ./                       # load without touching settings; /reload after edits
```

| Command / tool                               | Purpose                                                                                      |
| -------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `harnesskg_compile`, `harnesskg_render`      | Compile `kg_spec.json` + `train.jsonl` → `graph.json`; render memory for a query             |
| `/hkg-freeze <graph.json>`                   | Serve the frozen graph: each user prompt gets retrieved memory appended to the system prompt |
| `/hkg-unfreeze`                              | Detach it                                                                                    |
| `/hkg-lock <path>...` / `/hkg-unlock`        | Block `read`/`edit`/`write`/`grep`/`find`/`ls`/`bash` access to V_sel and test paths         |
| `/hkg-evolve <config.json>`                  | Run the evolutionary search (locks `valPath`/`testPath` for the run)                         |
| `/hkg-online <config.json>`                  | Run the streaming variant: answer each item, then reveal its label (locks `streamPath`)      |
| `/hkg-stop`                                  | Cancel a running `/hkg-evolve` or `/hkg-online`, keeping the result so far                   |
| `/hkg-build`, `/hkg-mutate`, `/hkg-compress` | Builder prompts (also used headlessly by `/hkg-evolve`)                                      |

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
  "search": {
    "seed": 0,
    "mode": "hypergraph",
    "retrievalScorer": "idf-jaccard",
    "scoring": "exact"
  }
}
```

`scoring` is `exact` (one label), `set` (exact label set), or `f1` (atomic-label F1, multi-label). `search.config` overrides any `DEFAULTS` constant for ablations (e.g. `{"budgetMultiplier": 4}`). The search budget is `budgetMultiplier × |V|` executor calls; `variantsPerMutate` (default 3, the paper's value) sets how many variant specs each mutate turn writes: mutate turns are the slowest builder step because every variant is a whole spec, so `1` or `2` makes smoke runs faster, at the cost of fewer proposals per generation (compress stays at 3). `maxBuilderCalls` caps builder turns (builder tokens dominate cost) and `maxStaleGenerations` (default 3) ends a search whose builder only repeats itself.

For a first smoke run use a small validation slice (10–20 items) with `"search": {"config": {"budgetMultiplier": 5}, "maxBuilderCalls": 4}` to check prompt formatting, `kg_spec.json` parse rate, and F0 failure-pack grounding before running a full split. The multiplier matters: two seed builds cost `2|V|`, every proposal in a generation is screened (`|F0|` calls each, `|F0| = |V|/2` on small slices) before the best one climbs `V_sel`, so 3 proposals plus one promotion need `4|V|`. With 3 a mutation cannot promote; 5 leaves room for a second generation.

Data files are JSONL: `{"index"?, "text", "label"}` (`label` may be a string array). `labels.txt` has one label per line (`#` comments allowed). The run writes `kg_spec.json`, `graph.json`, `search_result.json` to `outDir`.

Builder turns are headless `pi -p` runs in a staged workspace holding only `train.jsonl`, `labels.txt`, and (for mutation) the parent spec plus F0 failures, so V_sel is unreachable by construction. Staging happens in a fresh temp directory (`workDir` overrides it) so a builder's `ls ..` never lands beside the raw dataset or test split. This is staging, not a sandbox: the builder subprocess runs with `--no-extensions`, so the leakage guard does not apply there, and an absolute path guess would still resolve.

`search_result.json` includes a `diagnostics` block: builder calls and duplicate proposals; executor calls with `parsed` (a `final_answer` was recovered) and `repaired` (reply was not strict JSON); how often graph traversal fired against the flat path; and per candidate the F0 and V_sel mean scores (to tell F0 overfitting from real gains), the entry counts before and after `normalizeSpec`, exemplar indices that did not resolve against `train.jsonl`, and confusion density versus the 0.5 gate.

The executor is called directly at temperature 0, independent of the interactive session.

### `/hkg-online` config

The streaming variant (the paper's Appendix A.2) starts with an empty memory and reads no train or validation split. Each item of `streamPath` is answered and scored before its label is revealed; the revealed example enters the graph at once, and the builder revises the specification every 10 items (`onlineRevisionInterval`). There is no population, archive or validation selection, so the reported accuracy covers the whole stream, the learning period included.

```json
{
  "streamPath": "stream.jsonl",
  "outDir": "out-online",
  "dataset": "s2d",
  "executorModel": "anthropic/claude-3-5-haiku-latest",
  "builderModel": "anthropic/claude-sonnet-4-5",
  "search": { "scoring": "exact", "config": { "onlineRevisionInterval": 10 } }
}
```

Items are answered in file order, so shuffle the file beforehand. `labelsPath`, `workDir`, `builderThinking`, `taskFamily`, `search.retrievalScorer` and `search.labelFieldName` mean what they do for `/hkg-evolve`. Without `labelsPath` the label set is whatever the stream has revealed so far. A stream of N items takes `ceil(N / 10) - 1` builder turns, each asked for one specification. An executor call that fails after its retries scores that item 0, and a failed builder turn keeps the current specification; neither ends the stream.

The run writes `online_result.json` (per-item predictions and scores, builder revisions with their timings), the final `kg_spec.json` and `graph.json`, and `progress.jsonl` with one line per scored item, which survives a killed run.

### Inference-only consumers

```json
{
  "packages": [
    { "source": "git:github.com/gavmor/pi-hypergraph-memory", "skills": [], "prompts": [] }
  ]
}
```

## Development

```bash
bun install
bun run hooks      # once per clone: installs the lefthook pre-commit checks (dev only)
bun run typecheck
bun test
```

`lefthook` is a devDependency and is not run on install, so `pi install` of this package needs no dev tooling.

## Reconstructed details

The kernel follows the library-backed design brief. Pi-side pieces it did not specify were chosen here: the prompt-template wording (Listings D.2/D.3), the build-directive emphases used for diverse seed builds (`extensions/pi-bridge.ts`), and the `maxStaleGenerations` stop (default 3) that ends a search whose builder keeps returning duplicate specs.

## Attribution

This package is an independent TypeScript implementation of **HarnessKG** packaged for [Pi](https://pi.dev), based on:

> João Viterbo Vieira, José P. Carvalho, and A. Pedro Aguiar. _HarnessKG: Evolving Hypergraph Memory for LLM Context Engineering_. Faculty of Engineering & SYSTEC-ARISE, University of Porto, 2026. [arXiv:2612.19018](https://arxiv.org/abs/2612.19018)

All credit for the hypergraph memory representation, compilation schema, gated retrieval and rendering pipeline, and leakage-controlled evolutionary search belongs to the original authors. This repository is unaffiliated with them and reimplements the method from the paper specification with Pi-specific adaptations (a TypeScript kernel, Pi extension/skill/prompt packaging, and run controls such as `maxBuilderCalls` and `variantsPerMutate`).

_Not to be confused with [`wentinghu2025/harnesskg`](https://github.com/wentinghu2025/harnesskg), a separate RDF/OWL ontology project for multi-agent frameworks that shares the same name._

### Citation

```bibtex
@article{vieira2026harnesskg,
  title   = {HarnessKG: Evolving Hypergraph Memory for LLM Context Engineering},
  author  = {Vieira, Jo{\~a}o Viterbo and Carvalho, Jos{\'e} P. and Aguiar, A. Pedro},
  journal = {arXiv preprint arXiv:2612.19018},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.19018}
}
```

## License

[MIT](LICENSE).
