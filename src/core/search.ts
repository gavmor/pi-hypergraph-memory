import { crossover } from "./crossover.js";
import { compileGraph } from "./compiler.js";
import { buildExecutorPrompt, parseExecutorOutput, scoreAnswer } from "./executor.js";
import { labelsOfTrain, normalizeSpec } from "./normalize.js";
import { render } from "./renderer.js";
import { retrieve } from "./retriever.js";
import { mulberry32, shuffle } from "./rng.js";
import {
  atomicLabels,
  resolveConfig,
  type FailureItem,
  type HyperGraph,
  type ItemResult,
  type KgSpec,
  type SearchCandidateSummary,
  type SearchConfig,
  type SearchEvent,
  type SearchInputs,
  type SearchResult,
} from "./types.js";

export type { SearchConfig } from "./types.js";

class BudgetExhausted extends Error {}

interface Candidate {
  origin: string;
  spec: KgSpec;
  graph: HyperGraph;
  results: Map<number, ItemResult>; // keyed by position in the shuffled V
  chars: Map<number, number>; // render-only context size per position (no executor call)
}

async function mapLimit<T>(xs: readonly T[], limit: number, fn: (x: T) => Promise<void>): Promise<void> {
  let next = 0;
  let failed = false;
  const worker = async () => {
    while (!failed && next < xs.length) {
      try {
        await fn(xs[next++]!);
      } catch (e) {
        failed = true;
        throw e;
      }
    }
  };
  await Promise.all(Array.from({ length: Math.min(limit, xs.length) }, worker));
}

const mean = (xs: readonly number[]): number => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);

/**
 * Leakage-free evolutionary search (Alg. C.2).
 *
 * V is partitioned ONCE into folds of κ = min(25, ⌊|V|/2⌋). F0 is the only fold whose
 * failures reach the builder; V_sel = V \ F0 is used solely to rank candidates.
 * A candidate is promoted through rungs (successive halving by early elimination):
 *   1. gate  : m = 10 failure-biased F0 items, Δ ≥ 1 vs the reference parent
 *              (zero-failure parent: Δ ≥ 0 AND strictly smaller rendered context)
 *   2. F0    : the rest of F0, Δ ≥ 0
 *   3. folds : each V_sel fold in turn, Δ ≥ 0
 * Fully evaluated candidates are ranked on V_sel by shrunk mean (n0 = 8), ties broken
 * by smaller rendered context. Cost is counted in executor calls against B = 9·|V|.
 */
export async function runEvolutionLoop(io: SearchInputs, sc: SearchConfig = {}): Promise<SearchResult> {
  const cfg = resolveConfig(sc.config);
  const mode = sc.mode ?? "hypergraph";
  const multiLabel = sc.multiLabel ?? false;
  const populationSize = sc.populationSize ?? 4;
  const concurrency = sc.concurrency ?? 4;
  const variants = sc.variants ?? 3;
  const maxStale = sc.maxStaleGenerations ?? 3;
  const rng = mulberry32(sc.seed ?? 0);

  // Label inventory visible to the builder excludes labels seen only in V.
  const builderLabels = [...new Set([...(io.labels ?? []), ...labelsOfTrain(io.train)])];
  const allLabels = [...new Set([...builderLabels, ...labelsOfTrain(io.val)])];
  const trainIndices = new Set(io.train.map((t) => t.index));

  const V = shuffle(io.val, rng);
  if (V.length < 2) throw new Error("validation pool V needs at least 2 items");
  const kappa = Math.min(cfg.maxFoldSize, Math.floor(V.length / 2));
  const folds: number[][] = [];
  for (let i = 0; i < V.length; i += kappa) folds.push(Array.from({ length: Math.min(kappa, V.length - i) }, (_, k) => i + k));
  if (folds.length > 2 && folds[folds.length - 1]!.length < kappa / 2) folds[folds.length - 2]!.push(...folds.pop()!);
  const f0 = folds[0]!;
  const selFolds = folds.slice(1);
  const sel = selFolds.flat();
  const all = V.map((_, i) => i);

  const budget = sc.budget ?? cfg.budgetMultiplier * V.length;
  let spent = 0;
  const history: SearchEvent[] = [];
  const emit = (type: SearchEvent["type"], message: string) => {
    const e: SearchEvent = { type, message, spent, budget };
    history.push(e);
    io.onProgress?.(e);
  };

  const seen = new Set<string>();
  const adopt = (raws: readonly unknown[], origin: string): Candidate[] => {
    const out: Candidate[] = [];
    for (const raw of raws) {
      const { spec } = normalizeSpec(raw, { closedLabels: builderLabels, trainIndices, cfg });
      const { graph } = compileGraph(spec, io.train, cfg);
      if (seen.has(graph.specHash)) continue;
      seen.add(graph.specHash);
      out.push({ origin, spec, graph, results: new Map(), chars: new Map() });
    }
    return out;
  };

  const contextChars = (c: Candidate, pos: number): number => {
    let n = c.chars.get(pos);
    if (n === undefined) {
      n = render(retrieve(c.graph, V[pos]!.text, { mode, cfg }), cfg).chars;
      c.chars.set(pos, n);
    }
    return n;
  };
  const meanChars = (c: Candidate, positions: readonly number[]) => mean(positions.map((p) => contextChars(c, p)));

  const evalOne = async (c: Candidate, pos: number): Promise<void> => {
    const item = V[pos]!;
    const rendered = render(retrieve(c.graph, item.text, { mode, cfg }), cfg);
    c.chars.set(pos, rendered.chars);
    const raw = await io.executor(buildExecutorPrompt(c.graph, rendered.context, item.text, { multiLabel }), io.signal);
    const ans = parseExecutorOutput(raw, allLabels);
    const predicted = multiLabel ? ans.labels : ans.labels.slice(0, 1);
    const gold = atomicLabels(item.label);
    c.results.set(pos, {
      score: scoreAnswer(predicted, gold),
      predicted,
      gold,
      contextChars: rendered.chars,
      reasoning: ans.reasoning,
      parsed: ans.parsed,
    });
  };

  /** Evaluate missing positions, reserving budget up front; cached results are free. */
  const evalItems = async (c: Candidate, positions: readonly number[]): Promise<void> => {
    const todo = positions.filter((p) => !c.results.has(p));
    const run = todo.slice(0, Math.max(0, Math.min(todo.length, budget - spent)));
    spent += run.length;
    await mapLimit(run, concurrency, (p) => evalOne(c, p));
    if (run.length < todo.length) throw new BudgetExhausted();
  };

  const score = (c: Candidate, p: number) => c.results.get(p)!.score;
  const delta = (c: Candidate, ref: Candidate, positions: readonly number[]) =>
    positions.reduce((s, p) => s + score(c, p) - score(ref, p), 0);

  let prior = 0;
  const shrunk = (c: Candidate) =>
    (sel.reduce((s, p) => s + score(c, p), 0) + cfg.shrinkagePseudoCount * prior) / (sel.length + cfg.shrinkagePseudoCount);
  const summarize = (c: Candidate): SearchCandidateSummary => ({
    specHash: c.graph.specHash,
    origin: c.origin,
    vselMean: mean(sel.map((p) => score(c, p))),
    vselShrunk: shrunk(c),
    meanContextChars: meanChars(c, sel),
  });
  const rankPool = (pool: Candidate[]) =>
    pool.sort((a, b) => shrunk(b) - shrunk(a) || meanChars(a, sel) - meanChars(b, sel)).splice(populationSize);

  const failuresOf = (c: Candidate): FailureItem[] =>
    f0
      .filter((p) => score(c, p) < 1)
      .slice(0, cfg.maxFailurePackItems)
      .map((p) => {
        const r = c.results.get(p)!;
        return { index: V[p]!.index, text: V[p]!.text, gold: r.gold, predicted: r.predicted, reasoning: r.reasoning };
      });

  const confusionSummary = (c: Candidate): string => {
    const counts = new Map<string, number>();
    for (const p of f0) {
      const r = c.results.get(p)!;
      if (r.score >= 1) continue;
      const k = `${r.gold.join("+")} -> ${r.predicted.join("+") || "(no valid answer)"}`;
      counts.set(k, (counts.get(k) ?? 0) + 1);
    }
    return [...counts]
      .sort((a, b) => b[1] - a[1])
      .slice(0, cfg.maxConfusionPairs)
      .map(([k, n]) => `${n}x ${k}`)
      .join("\n");
  };

  /** Rung ladder; returns null when promoted, else the rejection reason. */
  const climb = async (c: Candidate, parent: Candidate): Promise<string | null> => {
    const fails = f0.filter((p) => score(parent, p) < 1);
    const zeroFail = fails.length === 0;
    if (zeroFail && meanChars(c, f0) >= meanChars(parent, f0)) return "context did not shrink";
    const rest = shuffle(f0.filter((p) => !fails.includes(p)), rng);
    const mini = [...fails, ...rest].slice(0, Math.min(cfg.minibatchSize, f0.length));
    await evalItems(c, mini);
    const gate = zeroFail ? 0 : 1;
    const d = delta(c, parent, mini);
    if (d < gate) return `gate Δ=${d.toFixed(2)} < ${gate}`;
    await evalItems(c, f0);
    if (delta(c, parent, f0) < 0) return "F0 regression";
    for (const [i, fold] of selFolds.entries()) {
      await evalItems(c, fold);
      if (delta(c, parent, fold) < 0) return `fold ${i + 1} regression`;
    }
    return null;
  };

  const pool: Candidate[] = [];
  try {
    // --- initial candidates -------------------------------------------------
    const initRaw = io.initialSpecs ?? (await io.builder({ kind: "init", train: io.train, labels: builderLabels }, io.signal));
    for (const c of adopt(initRaw, "init")) {
      try {
        await evalItems(c, all);
      } catch (e) {
        if (e instanceof BudgetExhausted) break;
        throw e;
      }
      pool.push(c);
    }
    if (!pool.length) throw new Error(`no initial candidate could be evaluated (needs |V| = ${V.length} executor calls, budget ${budget})`);
    prior = mean(pool.map((c) => mean(sel.map((p) => score(c, p)))));
    rankPool(pool);
    emit("init", `${pool.length} initial candidate(s); best V_sel ${summarize(pool[0]!).vselMean.toFixed(3)}`);

    // --- generations --------------------------------------------------------
    let stale = 0;
    for (let gen = 0; gen < (sc.maxGenerations ?? Infinity) && stale < maxStale && !io.signal?.aborted; gen++) {
      const parent = pool[0]!;
      const spentBefore = spent;
      const failures = failuresOf(parent);
      let cands: Candidate[] = [];
      try {
        if (failures.length === 0) {
          const raws = await io.builder({ kind: "compress", parent: parent.spec, train: io.train, labels: builderLabels, ratios: [0.1, 0.2, 0.3] }, io.signal);
          cands = adopt(raws, "compress");
        } else if (pool.length > 1 && rng() < cfg.crossoverProb) {
          const other = pool[1 + Math.floor(rng() * (pool.length - 1))]!;
          cands = adopt([crossover(parent.spec, other.spec, rng)], "crossover");
        } else {
          const raws = await io.builder(
            { kind: "mutate", parent: parent.spec, train: io.train, labels: builderLabels, failures, confusionSummary: confusionSummary(parent), variants },
            io.signal,
          );
          cands = adopt(raws, "mutate");
        }
      } catch (e) {
        if (io.signal?.aborted) throw e;
        emit("builder_error", e instanceof Error ? e.message : String(e));
      }

      for (const c of cands) {
        emit("candidate", `${c.origin} ${c.graph.specHash}`);
        const reason = await climb(c, parent);
        if (reason) emit("rejected", `${c.origin} ${c.graph.specHash}: ${reason}`);
        else {
          pool.push(c);
          rankPool(pool);
          emit("promoted", `${c.origin} ${c.graph.specHash}: V_sel ${summarize(c).vselMean.toFixed(3)}`);
        }
      }
      stale = spent === spentBefore ? stale + 1 : 0;
    }
  } catch (e) {
    if (!(e instanceof BudgetExhausted) && !io.signal?.aborted) throw e;
  }
  if (!pool.length) throw new Error("search aborted before any candidate was evaluated");
  emit("done", `spent ${spent}/${budget}`);

  const best = pool[0]!;
  return {
    best: { spec: best.spec, graph: best.graph, summary: summarize(best) },
    pool: pool.map(summarize),
    history,
    spent,
    budget,
    folds: { f0: f0.length, vsel: sel.length, kappa },
  };
}
