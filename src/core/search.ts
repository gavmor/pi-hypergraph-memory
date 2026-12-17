import { uniformFloat64 } from "pure-rand/distribution/uniformFloat64";
import { uniformInt } from "pure-rand/distribution/uniformInt";
import { xoroshiro128plus } from "pure-rand/generator/xoroshiro128plus";
import type { RandomGenerator } from "pure-rand/types/RandomGenerator";
import pLimit from "p-limit";
import * as R from "remeda";
import { addOnlineExample, compileSpec, computeConfusionDensity } from "./compiler.js";
import { crossoverSpecs, selectLeastOverlappingPair } from "./crossover.js";
import { callExecutorWithRetry, formatExecutorPrompt, parseExecutorOutput } from "./executor.js";
import {
  describeRawSpec,
  describeSpec,
  hashSpec,
  normalizeLabelValue,
  normalizeSpec,
} from "./normalize.js";
import { retrieveAndRender } from "./renderer.js";
import { createRetrievalIndex, type RetrievalIndex } from "./retriever.js";
import {
  resolveConfig,
  type BuilderFn,
  type BuilderTurn,
  type CandidateDiagnostics,
  type EvaluatedCandidate,
  type EvolutionDiagnostics,
  type EvolutionResult,
  type ExecutorFn,
  type FailurePack,
  type HarnessConfig,
  type ItemScorer,
  type KgSpec,
  type LabeledRecord,
  type OnlinePrediction,
  type OnlineProgress,
  type OnlineResult,
  type OnlineRevision,
  type RetrievalMode,
  type RetrievalScorer,
} from "./types.js";

const swapped = <T>(items: readonly T[], i: number, j: number): T[] =>
  items.map((item, k) => (k === i ? items[j]! : k === j ? items[i]! : item));

const shuffleDeterministic = <T>(items: readonly T[], rng: RandomGenerator): T[] =>
  R.range(1, items.length).reduce(
    (acc: T[], k) => {
      const i = items.length - k;
      return swapped(acc, i, uniformInt(rng, 0, i));
    },
    [...items],
  );

export function partitionValidationFolds(
  validation: readonly LabeledRecord[],
  seed: number,
  maxFoldSize = 25,
): LabeledRecord[][] {
  const shuffled = shuffleDeterministic(validation, xoroshiro128plus(seed));
  const kappa = Math.max(1, Math.min(maxFoldSize, Math.floor(shuffled.length / 2)));
  return R.chunk(shuffled, kappa);
}

export const computeShrunkMean = (scores: readonly number[], popMean: number, n0 = 8): number =>
  (R.sumBy(scores, (s) => s) + n0 * popMean) / (scores.length + n0);

interface ItemEval {
  score: number;
  predicted: string;
  contextChars: number;
  goldInContext: boolean;
}

function buildFailurePack(
  f0: readonly LabeledRecord[],
  evals: Map<number, ItemEval>,
  cfg: HarnessConfig,
): FailurePack {
  const failures = R.pipe(
    f0,
    R.map((item) => {
      const rec = evals.get(item.index);
      if (!rec || rec.score >= 1) return null;
      return {
        index: item.index,
        text: item.text,
        gold: item.label,
        predicted: rec.predicted,
        score: rec.score,
        goldInContext: rec.goldInContext,
      };
    }),
    R.filter(R.isNonNullish),
  );

  const confusionPairs = R.pipe(
    failures,
    R.countBy((f) => `${normalizeLabelValue(f.gold).join(", ")}\0${f.predicted || "<empty>"}`),
    R.entries(),
    R.map(([k, count]) => {
      const [gold = "", predicted = ""] = k.split("\0");
      return { gold, predicted, count };
    }),
    R.sortBy([(p) => p.count, "desc"], [(p) => p.gold, "asc"]),
    R.take(cfg.maxConfusionPairs),
  );

  return { failures: failures.slice(0, cfg.maxFailurePackItems), confusionPairs };
}

function perLabelCredit(
  f0: readonly LabeledRecord[],
  evals: Map<number, ItemEval>,
): Map<string, number> {
  const pairs = f0.flatMap((item) => {
    const rec = evals.get(item.index);
    return rec ? normalizeLabelValue(item.label).map((lbl) => ({ lbl, score: rec.score })) : [];
  });
  return new Map(
    R.entries(R.groupBy(pairs, (p) => p.lbl)).map(([lbl, grp]) => [
      lbl,
      R.sumBy(grp, (g) => g.score) / grp.length,
    ]),
  );
}

const pairedDelta = (
  a: Map<number, ItemEval>,
  b: Map<number, ItemEval>,
  ids: readonly number[],
): number =>
  R.sumBy(ids, (id) => {
    const ca = a.get(id);
    const cb = b.get(id);
    if (!ca || !cb) return 0;
    return Math.sign(ca.score - cb.score);
  });

/**
 * Archive = the Pareto-non-dominated candidates on the per-item score vector. Every candidate that
 * uniquely answers some item is non-dominated (nothing can match it on that item), so complementary
 * specialists are kept; a candidate that dominates the rest is kept too, and dominated ones drop out.
 */
export function updateArchive(
  full: readonly EvaluatedCandidate[],
  cache: Map<string, Map<number, ItemEval>>,
  allIds: readonly number[],
): EvaluatedCandidate[] {
  const score = (c: EvaluatedCandidate, id: number) => cache.get(c.specHash)?.get(id)?.score ?? 0;
  const dominates = (a: EvaluatedCandidate, b: EvaluatedCandidate) =>
    allIds.every((id) => score(a, id) >= score(b, id)) &&
    allIds.some((id) => score(a, id) > score(b, id));
  return full.filter((c) => !full.some((o) => o !== c && dominates(o, c)));
}

function sampleFrontierParent(
  archive: readonly EvaluatedCandidate[],
  cache: Map<string, Map<number, ItemEval>>,
  allIds: readonly number[],
  rng: RandomGenerator,
): EvaluatedCandidate {
  const weights = archive.map(
    (cand) =>
      1 +
      R.sumBy(allIds, (id) => {
        const s = cache.get(cand.specHash)?.get(id)?.score ?? 0;
        if (s <= 0) return 0;
        const otherMax = Math.max(
          0,
          ...archive
            .filter((o) => o !== cand)
            .map((o) => cache.get(o.specHash)?.get(id)?.score ?? 0),
        );
        return s > otherMax ? 2 : s === otherMax ? 1 : 0;
      }),
  );
  let r = uniformFloat64(rng) * R.sumBy(weights, (w) => w);
  for (let i = 0; i < archive.length; i++) {
    r -= weights[i]!;
    if (r <= 0) return archive[i]!;
  }
  return archive[archive.length - 1]!;
}

export interface SearchProgress {
  spent: number;
  budget: number;
  generation: number;
  message: string;
  /** Snapshot of everything measured so far, so a killed run still leaves evidence. */
  diagnostics?: EvolutionDiagnostics;
}

export interface SearchOptions {
  trainRecords: readonly LabeledRecord[];
  validationRecords: readonly LabeledRecord[];
  closedLabels?: readonly string[];
  seed?: number;
  mode?: RetrievalMode;
  retrievalScorer?: RetrievalScorer;
  labelFieldName?: string;
  config?: Partial<HarnessConfig>;
  builder: BuilderFn;
  executor: ExecutorFn;
  scorer: ItemScorer;
  /** Cancels in-flight executor calls and ends the search with the best fully evaluated candidate. */
  signal?: AbortSignal;
  onProgress?: (p: SearchProgress) => void;
  /** Stop after this many consecutive generations that spend no executor budget (e.g. builder keeps repeating itself). Default 3. */
  maxStaleGenerations?: number;
  /** Hard cap on builder invocations (builder tokens dominate cost); unlimited when omitted. */
  maxBuilderCalls?: number;
  /** Parallel executor calls per candidate evaluation. Default 4. */
  executorConcurrency?: number;
}

export async function runEvolutionarySearch(opts: SearchOptions): Promise<EvolutionResult> {
  const cfg = resolveConfig(opts.config);
  if (!Number.isInteger(cfg.variantsPerMutate) || cfg.variantsPerMutate < 1)
    throw new Error(`variantsPerMutate must be a positive integer, got ${cfg.variantsPerMutate}`);
  const seed = opts.seed ?? 42;
  const rng = xoroshiro128plus(seed);
  const folds = partitionValidationFolds(opts.validationRecords, seed, cfg.maxFoldSize);
  const f0 = folds[0] ?? [];
  const vSelIds = folds
    .slice(1)
    .flat()
    .map((r) => r.index);
  const allValIds = opts.validationRecords.map((r) => r.index);
  const rankIds = vSelIds.length ? vSelIds : allValIds;
  // F0 can be smaller than the minibatch on small validation slices; budget checks must use what a screen really costs.
  const screenSize = Math.max(1, Math.min(cfg.minibatchSize, f0.length));
  const budget = cfg.budgetMultiplier * opts.validationRecords.length;
  const maxStale = opts.maxStaleGenerations ?? 3;
  const maxBuilderCalls = opts.maxBuilderCalls ?? Infinity;
  let builderCalls = 0;
  const trainIndices = new Set(opts.trainRecords.map((r) => r.index));
  // Fold scores are derived from evalCache at snapshot time, so they are not stored.
  const candDiag = new Map<string, Omit<CandidateDiagnostics, "f0" | "vSel">>();
  const builderStats = { proposed: 0, duplicates: 0 };
  const builderTurns: BuilderTurn[] = [];
  const limit = pLimit(Math.max(1, opts.executorConcurrency ?? 4));
  const executorStats = { calls: 0, parsed: 0, repaired: 0, unparsedSamples: [] as string[] };
  const traversalStats = { scored: 0, fired: 0 };
  const builderAvailable = () => builderCalls < maxBuilderCalls;
  let spent = 0;
  let gen = 0;

  const foldScore = (hash: string, ids: readonly number[]) => {
    const m = evalCache.get(hash);
    const scores = ids.map((id) => m?.get(id)?.score).filter(R.isNonNullish);
    return { score: scores.length ? R.sum(scores) / scores.length : null, items: scores.length };
  };
  const snapshotDiagnostics = (): EvolutionDiagnostics => ({
    builder: { calls: builderCalls, ...builderStats, turns: [...builderTurns] },
    executor: { ...executorStats, unparsedSamples: [...executorStats.unparsedSamples] },
    traversal: { ...traversalStats },
    candidates: [...candDiag.values()].map((c) => ({
      ...c,
      f0: foldScore(
        c.specHash,
        f0.map((r) => r.index),
      ),
      vSel: foldScore(c.specHash, rankIds),
    })),
  });
  const progress = (message: string) => {
    if (opts.onProgress) {
      opts.onProgress({
        spent,
        budget,
        generation: gen,
        message,
        diagnostics: snapshotDiagnostics(),
      });
    }
  };

  // A failed builder turn (timeout, bad exit, no output) costs that generation, not the whole search.
  const callBuilder: BuilderFn = async (req) => {
    builderCalls++;
    progress(`builder ${req.operator} started`);
    const t0 = Date.now();
    try {
      const specs = await opts.builder({ ...req, signal: opts.signal });
      builderTurns.push({ operator: req.operator, ms: Date.now() - t0, returned: specs.length });
      progress(
        `builder ${req.operator} returned ${specs.length} spec(s) in ${Math.round((Date.now() - t0) / 1000)}s`,
      );
      return specs;
    } catch (e) {
      const fatal = typeof e === "object" && e !== null && "fatal" in e && e.fatal === true;
      if (opts.signal?.aborted || fatal) throw e;
      const error = e instanceof Error ? e.message : String(e);
      builderTurns.push({ operator: req.operator, ms: Date.now() - t0, returned: 0, error });
      progress(`builder ${req.operator} failed: ${error}`);
      return [];
    }
  };
  const evalCache = new Map<string, Map<number, ItemEval>>();
  const indexCache = new Map<string, RetrievalIndex>();
  const allCands = new Map<string, EvaluatedCandidate>();
  // Candidates that failed screening or regressed on the fold ladder are discarded, never reconsidered.
  const rejected = new Set<string>();
  const screenDelta = new Map<string, number>();

  const register = (
    rawSpec: KgSpec,
    lineage: EvaluatedCandidate["lineage"],
  ): EvaluatedCandidate | null => {
    builderStats.proposed++;
    const spec = normalizeSpec(rawSpec, { closedLabels: opts.closedLabels, config: cfg });
    const specHash = hashSpec(spec);
    if (allCands.has(specHash)) {
      builderStats.duplicates++;
      return null;
    }

    const cand: EvaluatedCandidate = {
      specHash,
      spec,
      graph: compileSpec(spec, opts.trainRecords, {
        closedLabels: opts.closedLabels,
        config: cfg,
        source: lineage.operator,
      }),
      lineage,
      evaluatedItemIds: new Set(),
      fullyEvaluated: false,
      meanContextChars: 0,
    };
    allCands.set(specHash, cand);
    candDiag.set(specHash, {
      specHash,
      operator: lineage.operator,
      generation: lineage.generation,
      raw: describeRawSpec(rawSpec),
      normalized: describeSpec(spec),
      compiledExemplars: spec.exemplars.filter((i) => trainIndices.has(i)).length,
      confusionDensity: computeConfusionDensity(cand.graph),
      executorCalls: 0,
      parsed: 0,
      repaired: 0,
      traversalFired: 0,
    });
    evalCache.set(specHash, new Map());
    return cand;
  };

  const evaluate = async (
    cand: EvaluatedCandidate,
    items: readonly LabeledRecord[],
  ): Promise<boolean> => {
    const map = evalCache.get(cand.specHash)!;
    const index =
      indexCache.get(cand.specHash) ?? createRetrievalIndex(cand.graph, opts.retrievalScorer);
    indexCache.set(cand.specHash, index);

    const pending = items.filter((item) => !map.has(item.index));
    // Reserve budget up front so concurrent calls can never overshoot it.
    const run = pending.slice(0, Math.max(0, budget - spent));
    let failed = false;
    await Promise.all(
      run.map((item) =>
        limit(async () => {
          if (failed) return;
          opts.signal?.throwIfAborted();
          try {
            const rendered = retrieveAndRender(cand.graph, item.text, {
              mode: opts.mode,
              scorer: opts.retrievalScorer,
              config: cfg,
              index,
              goldLabels: normalizeLabelValue(item.label),
              labelFieldName: opts.labelFieldName,
            });
            const raw = await callExecutorWithRetry(
              opts.executor,
              formatExecutorPrompt(rendered.context, item.text),
              {
                temperature: cfg.executorTemperature,
                maxTokens: cfg.executorMaxTokens,
                timeoutMs: cfg.executorTimeoutMs,
                maxRetries: cfg.executorMaxRetries,
                signal: opts.signal,
              },
            );
            const parsed = parseExecutorOutput(raw);
            const diag = candDiag.get(cand.specHash)!;
            diag.executorCalls++;
            executorStats.calls++;
            traversalStats.scored++;
            if (parsed.parseOk) {
              diag.parsed++;
              executorStats.parsed++;
            } else if (executorStats.unparsedSamples.length < 3) {
              executorStats.unparsedSamples.push(raw.slice(0, 300));
            }
            if (parsed.repaired) {
              diag.repaired++;
              executorStats.repaired++;
            }
            if (rendered.traversalUsed) {
              diag.traversalFired++;
              traversalStats.fired++;
            }
            map.set(item.index, {
              score: opts.scorer(parsed.finalAnswer, item.label),
              predicted: parsed.finalAnswer,
              contextChars: rendered.charCount,
              goldInContext: rendered.goldLabelInContext,
            });
            cand.evaluatedItemIds.add(item.index);
            spent++;
          } catch (e) {
            failed = true; // stop queued items; in-flight ones finish on their own
            throw e;
          }
        }),
      ),
    );
    const vals = Array.from(map.values());
    cand.meanContextChars = vals.length ? R.sumBy(vals, (v) => v.contextChars) / vals.length : 0;
    cand.fullyEvaluated = allValIds.every((id) => map.has(id));
    return run.length === pending.length;
  };

  const popMean = (): number => {
    const scores = Array.from(evalCache.values()).flatMap((m) =>
      rankIds.map((id) => m.get(id)?.score).filter(R.isNonNullish),
    );
    return scores.length ? R.sumBy(scores, (s) => s) / scores.length : 0;
  };

  const rankByShrunk = (cands: readonly EvaluatedCandidate[]): EvaluatedCandidate[] => {
    const pm = popMean();
    return R.sortBy(
      cands,
      [
        (c) =>
          computeShrunkMean(
            rankIds.map((id) => evalCache.get(c.specHash)?.get(id)?.score).filter(R.isNonNullish),
            pm,
            cfg.shrinkagePseudoCount,
          ),
        "desc",
      ],
      [(c) => c.meanContextChars, "asc"],
    );
  };

  const full: EvaluatedCandidate[] = [];
  let archive: EvaluatedCandidate[] = [];

  try {
    // Seed with 2 diverse builds evaluated on all of V
    for (let d = 0; d < cfg.seedBuilds && builderAvailable(); d++) {
      const [spec] = await callBuilder({
        operator: "build",
        directiveIndex: d,
        trainRecords: opts.trainRecords,
        closedLabels: opts.closedLabels,
      });
      const cand = spec
        ? register(spec, { operator: "build", parentHashes: [], generation: 0 })
        : null;
      if (cand && (await evaluate(cand, opts.validationRecords)) && cand.fullyEvaluated) {
        full.push(cand);
        progress(`seed build ${d + 1}/${cfg.seedBuilds} evaluated`);
      }
    }

    archive = updateArchive(full, evalCache, allValIds);
    let lastPromoted: EvaluatedCandidate | null = null;
    let lastRejected = false;
    let stale = 0;

    while (
      budget - spent >= screenSize &&
      full.length &&
      stale < maxStale &&
      builderAvailable() &&
      !opts.signal?.aborted
    ) {
      gen++;
      const spentBefore = spent;
      const parent = lastPromoted ?? sampleFrontierParent(archive, evalCache, allValIds, rng);
      const pack = buildFailurePack(f0, evalCache.get(parent.specHash)!, cfg);
      const isCompress = pack.failures.length === 0;

      const proposals: Array<{
        cand: EvaluatedCandidate;
        ref: EvaluatedCandidate;
        isCompress: boolean;
      }> = [];
      const revs = await callBuilder({
        operator: isCompress ? "compress" : "mutate",
        ...(isCompress ? {} : { variantCount: cfg.variantsPerMutate }),
        parentSpec: parent.spec,
        failurePack: isCompress ? undefined : pack,
        trainRecords: opts.trainRecords,
        closedLabels: opts.closedLabels,
      });
      for (const r of revs.slice(0, isCompress ? 3 : cfg.variantsPerMutate)) {
        const c = register(r, {
          operator: isCompress ? "compress" : "mutate",
          parentHashes: [parent.specHash],
          generation: gen,
        });
        if (c) proposals.push({ cand: c, ref: parent, isCompress });
      }

      if (!lastPromoted) {
        if (archive.length >= 2 && uniformFloat64(rng) < cfg.crossoverProb) {
          const scoresOnly = new Map(
            Array.from(evalCache.entries()).map(([h, m]) => [
              h,
              new Map(Array.from(m.entries()).map(([k, v]) => [k, v.score])),
            ]),
          );
          const pair = selectLeastOverlappingPair(archive, scoresOnly, allValIds);
          if (pair) {
            const [pA, pB] = pair;
            const stronger = rankByShrunk(pair)[0]!;
            const child = register(
              crossoverSpecs(
                pA.spec,
                pB.spec,
                perLabelCredit(f0, evalCache.get(pA.specHash)!),
                perLabelCredit(f0, evalCache.get(pB.specHash)!),
                {
                  closedLabels: opts.closedLabels,
                  config: cfg,
                  preferParent: stronger === pA ? "A" : "B",
                },
              ),
              { operator: "crossover", parentHashes: [pA.specHash, pB.specHash], generation: gen },
            );
            if (child) proposals.push({ cand: child, ref: stronger, isCompress: false });
          }
        }

        // A fresh restart build is only worth its cost if the remaining budget can screen it
        // alongside the proposals already queued.
        if (
          lastRejected &&
          builderAvailable() &&
          budget - spent >= (proposals.length + 1) * screenSize
        ) {
          const [fresh] = await callBuilder({
            operator: "build",
            directiveIndex: gen % 4,
            trainRecords: opts.trainRecords,
            closedLabels: opts.closedLabels,
          });
          const c = fresh
            ? register(fresh, { operator: "build", parentHashes: [], generation: gen })
            : null;
          if (c) proposals.push({ cand: c, ref: rankByShrunk(full)[0]!, isCompress: false });
        }
      }

      // Screen on failure-biased m-item minibatch
      const survivors: Array<{ cand: EvaluatedCandidate; ref: EvaluatedCandidate; delta: number }> =
        [];
      for (const p of proposals) {
        if (budget - spent < screenSize) break;
        const refEval = evalCache.get(p.ref.specHash)!;
        const mini = [
          ...f0.filter((i) => (refEval.get(i.index)?.score ?? 0) < 1),
          ...f0.filter((i) => (refEval.get(i.index)?.score ?? 0) >= 1),
        ].slice(0, screenSize);
        if (!(await evaluate(p.cand, mini))) break;

        const delta = pairedDelta(
          evalCache.get(p.cand.specHash)!,
          refEval,
          mini.map((i) => i.index),
        );
        if (
          delta >= 1 ||
          (p.isCompress && delta >= 0 && p.cand.meanContextChars < p.ref.meanContextChars)
        ) {
          screenDelta.set(p.cand.specHash, delta);
          progress(
            `screened ${p.cand.lineage.operator} ${p.cand.specHash.slice(0, 8)}: delta ${delta}, survives`,
          );
          survivors.push({ cand: p.cand, ref: p.ref, delta });
        } else {
          rejected.add(p.cand.specHash);
          progress(
            `screened ${p.cand.lineage.operator} ${p.cand.specHash.slice(0, 8)}: delta ${delta}, rejected`,
          );
        }
      }

      const best = R.first(
        R.sortBy(survivors, [(s) => s.delta, "desc"], [(s) => s.cand.meanContextChars, "asc"]),
      );
      let promoted: EvaluatedCandidate | null = null;
      if (best) {
        const refEval = evalCache.get(best.ref.specHash)!;
        const climbed: number[] = [];
        let alive = true;
        for (const fold of folds) {
          if (!(await evaluate(best.cand, fold))) {
            alive = false;
            break;
          }
          climbed.push(...fold.map((i) => i.index));
          if (pairedDelta(evalCache.get(best.cand.specHash)!, refEval, climbed) < 0) {
            alive = false;
            rejected.add(best.cand.specHash);
            break;
          }
        }
        if (alive && best.cand.fullyEvaluated) {
          full.push(best.cand);
          archive = updateArchive(full, evalCache, allValIds);
          promoted = best.cand;
        }
      }
      lastPromoted = promoted;
      lastRejected = promoted === null;
      stale = spent === spentBefore ? stale + 1 : 0;
      progress(
        promoted
          ? `promoted ${promoted.lineage.operator} ${promoted.specHash.slice(0, 8)}`
          : "no promotion",
      );
    }

    // Spend leftover budget to complete the top partially evaluated candidate
    // Two tiers: candidates with V_sel evidence rank by shrunk mean. Screening survivors that only have
    // F0 scores all shrink to the same value, so they rank by screening delta, then F0 mean score.
    const partial = opts.signal?.aborted
      ? []
      : Array.from(allCands.values()).filter(
          (c) => !c.fullyEvaluated && !rejected.has(c.specHash) && c.evaluatedItemIds.size > 0,
        );
    const hasSel = (c: EvaluatedCandidate) =>
      rankIds.some((id) => evalCache.get(c.specHash)?.has(id));
    const f0Mean = (c: EvaluatedCandidate) =>
      R.sumBy(f0, (i) => evalCache.get(c.specHash)?.get(i.index)?.score ?? 0) /
      Math.max(1, f0.length);
    const withSel = partial.filter(hasSel);
    const topPartial = withSel.length
      ? rankByShrunk(withSel)[0]
      : R.first(
          R.sortBy(
            partial,
            [(c) => screenDelta.get(c.specHash) ?? 0, "desc"],
            [f0Mean, "desc"],
            [(c) => c.meanContextChars, "asc"],
          ),
        );
    if (
      topPartial &&
      opts.validationRecords.length - topPartial.evaluatedItemIds.size <= budget - spent
    ) {
      if ((await evaluate(topPartial, opts.validationRecords)) && topPartial.fullyEvaluated) {
        full.push(topPartial);
        archive = updateArchive(full, evalCache, allValIds);
      }
    }
  } catch (e) {
    // Cancellation ends the search with whatever is fully evaluated; anything else is a real failure.
    if (!opts.signal?.aborted) throw e;
  }

  if (!full.length && opts.signal?.aborted) {
    throw new Error("search cancelled before any candidate was fully evaluated");
  }
  if (!full.length) {
    throw new Error(
      `no candidate was fully evaluated (needs |V| = ${opts.validationRecords.length} executor calls, budget ${budget}); the builder may have returned no valid spec`,
    );
  }
  const winner = rankByShrunk(full)[0]!;
  const wMap = evalCache.get(winner.specHash)!;
  return {
    diagnostics: snapshotDiagnostics(),
    winner,
    winnerSelectionScore: computeShrunkMean(
      rankIds.map((id) => wMap.get(id)?.score ?? 0),
      popMean(),
      cfg.shrinkagePseudoCount,
    ),
    winnerRawValScore:
      R.sumBy(allValIds, (id) => wMap.get(id)?.score ?? 0) / Math.max(1, allValIds.length),
    archive,
    candidatesEvaluated: allCands.size,
    spentEvaluations: spent,
    budget,
  };
}

/**
 * Appendix A.2: prequential streaming variant. Memory starts empty; each item is answered and scored
 * before its label is revealed, the revealed example enters the graph at once, and the builder revises
 * the specification every `onlineRevisionInterval` items. No population, archive or validation selection.
 * A failed executor call scores its item 0 and a failed builder turn keeps the current specification,
 * so one bad call does not lose the stream.
 */
export async function runOnlineStream(opts: {
  stream: readonly LabeledRecord[];
  closedLabels?: readonly string[];
  retrievalScorer?: RetrievalScorer;
  labelFieldName?: string;
  config?: Partial<HarnessConfig>;
  builder: BuilderFn;
  executor: ExecutorFn;
  scorer: ItemScorer;
  /** Abort to stop the stream; the result covers the items scored so far. */
  signal?: AbortSignal;
  onProgress?: (p: OnlineProgress) => void;
}): Promise<OnlineResult> {
  const cfg = resolveConfig(opts.config);
  let spec: KgSpec = { labels: {}, exemplars: [], rules: [] };
  const observed: LabeledRecord[] = [];
  let graph = compileSpec(spec, observed, {
    closedLabels: opts.closedLabels,
    config: cfg,
    source: "online:init",
    split: "stream",
  });
  const history = new Map<number, ItemEval>();
  const predictions: OnlinePrediction[] = [];
  const revisions: OnlineRevision[] = [];
  const meanScore = () => R.sumBy(predictions, (p) => p.score) / Math.max(1, predictions.length);
  const progress = (message: string, item?: OnlinePrediction) =>
    opts.onProgress?.({
      answered: predictions.length,
      total: opts.stream.length,
      meanScore: meanScore(),
      message,
      ...(item ? { item } : {}),
    });

  for (let i = 0; i < opts.stream.length && !opts.signal?.aborted; i++) {
    const item = opts.stream[i]!;
    const rendered = retrieveAndRender(graph, item.text, {
      scorer: opts.retrievalScorer,
      config: cfg,
      goldLabels: normalizeLabelValue(item.label),
      labelFieldName: opts.labelFieldName,
    });
    let raw: string | undefined;
    let error: string | undefined;
    try {
      raw = await callExecutorWithRetry(
        opts.executor,
        formatExecutorPrompt(rendered.context, item.text),
        {
          temperature: cfg.executorTemperature,
          maxTokens: cfg.executorMaxTokens,
          timeoutMs: cfg.executorTimeoutMs,
          maxRetries: cfg.executorMaxRetries,
          signal: opts.signal,
        },
      );
    } catch (e) {
      if (opts.signal?.aborted) break;
      error = e instanceof Error ? e.message : String(e);
    }
    const reply = raw === undefined ? undefined : parseExecutorOutput(raw);
    const prediction: OnlinePrediction = {
      index: item.index,
      predicted: reply?.finalAnswer ?? "",
      score: reply ? opts.scorer(reply.finalAnswer, item.label) : 0,
      contextChars: rendered.charCount,
      parseOk: reply?.parseOk ?? false,
      ...(error !== undefined ? { error } : {}),
    };
    predictions.push(prediction);
    history.set(item.index, {
      score: prediction.score,
      predicted: prediction.predicted,
      contextChars: rendered.charCount,
      goldInContext: rendered.goldLabelInContext,
    });

    // The label is revealed only now, after the item is scored.
    observed.push(item);
    graph = addOnlineExample(graph, item);
    progress(`item ${i + 1}/${opts.stream.length} scored ${prediction.score}`, prediction);

    const due = (i + 1) % cfg.onlineRevisionInterval === 0 && i + 1 < opts.stream.length;
    if (!due || opts.signal?.aborted) continue;
    // Until a revision lands there is no specification to mutate.
    const operator = revisions.some((r) => r.returned > 0) ? "mutate" : "build";
    progress(`builder ${operator} started after ${i + 1} items`);
    const t0 = Date.now();
    try {
      const [rev] = await opts.builder({
        operator,
        parentSpec: spec,
        failurePack: buildFailurePack(observed, history, cfg),
        // Only the first variant is applied, so ask for one.
        ...(operator === "mutate" ? { variantCount: 1 } : {}),
        trainRecords: observed,
        closedLabels: opts.closedLabels,
        signal: opts.signal,
      });
      revisions.push({ afterItems: i + 1, operator, ms: Date.now() - t0, returned: rev ? 1 : 0 });
      if (rev) {
        spec = normalizeSpec(rev, { closedLabels: opts.closedLabels, config: cfg });
        graph = compileSpec(spec, observed, {
          closedLabels: opts.closedLabels,
          config: cfg,
          source: `online:step_${i + 1}`,
          split: "stream",
        });
      }
      progress(
        `builder ${operator} ${rev ? "revised the specification" : "returned nothing"} in ${Math.round((Date.now() - t0) / 1000)}s`,
      );
    } catch (e) {
      if (opts.signal?.aborted) break;
      if (typeof e === "object" && e !== null && "fatal" in e && e.fatal === true) throw e;
      const message = e instanceof Error ? e.message : String(e);
      revisions.push({
        afterItems: i + 1,
        operator,
        ms: Date.now() - t0,
        returned: 0,
        error: message,
      });
      progress(`builder ${operator} failed: ${message}`);
    }
  }

  return {
    meanScore: meanScore(),
    meanContextChars: R.sumBy(predictions, (p) => p.contextChars) / Math.max(1, predictions.length),
    predictions,
    revisions,
    cancelled: predictions.length < opts.stream.length,
    finalGraph: graph,
    finalSpec: spec,
  };
}
