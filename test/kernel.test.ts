import { describe, expect, test } from "bun:test";
import {
  binarizeHypergraph,
  compileSpec,
  deserializeHypergraph,
  entityIdFor,
  serializeHypergraph,
} from "../src/core/compiler.js";
import { crossoverSpecs, selectLeastOverlappingPair } from "../src/core/crossover.js";
import {
  callExecutorWithRetry,
  exactLabelScorer,
  exactSetScorer,
  multiLabelAtomicF1Scorer,
  parseExecutorOutput,
} from "../src/core/executor.js";
import {
  canonicalizeLabel,
  describeRawSpec,
  describeSpec,
  hashSpec,
  normalizeSpec,
} from "../src/core/normalize.js";
import { retrieveAndRender, renderSubgraph } from "../src/core/renderer.js";
import { retrieveSubgraph } from "../src/core/retriever.js";
import {
  computeShrunkMean,
  partitionValidationFolds,
  runEvolutionarySearch,
  runOnlineStream,
  updateArchive,
} from "../src/core/search.js";
import { computeSharedAffixes, createTextRanker, stripAffixes } from "../src/core/similarity.js";
import type {
  BuilderFn,
  EvaluatedCandidate,
  ExecutorFn,
  KgSpec,
  LabeledRecord,
} from "../src/core/types.js";

const LABELS = ["fruit", "vehicle", "tool"];
const BODIES: Array<[string, string]> = [
  ["fruit", "ripe apple orchard harvest sweet"],
  ["fruit", "banana peel yellow sweet tropical"],
  ["fruit", "red apple pie baking cinnamon"],
  ["vehicle", "pickup truck engine diesel highway"],
  ["vehicle", "red sports car engine racing"],
  ["vehicle", "city bus route passengers diesel"],
  ["tool", "steel hammer nail carpentry"],
  ["tool", "wrench bolt garage steel torque"],
  ["tool", "hand saw wood carpentry blade"],
];
const train: LabeledRecord[] = BODIES.map(([label, body], i) => ({
  index: i,
  text: `Classify: ${body} END`,
  label,
}));
const strippedBodies = new Set(BODIES.map(([, b]) => b));

const SPEC: KgSpec = {
  labels: {
    fruit: {
      cues: ["sweet edible produce"],
      distinguish: [{ against: "vehicle", rule: "fruit is eaten, vehicles are driven" }],
    },
    vehicle: {
      cues: ["engine and road"],
      distinguish: [{ against: "tool", rule: "vehicles carry people, tools do work" }],
    },
    tool: { cues: ["hand work with steel"], distinguish: [] },
  },
  exemplars: [0, 1, 2, 3, 4, 5, 6, 7, 8],
  rules: ["Prefer the label whose cues match the main noun."],
};

const compile = (spec: KgSpec = SPEC, records = train) =>
  compileSpec(spec, records, { closedLabels: LABELS });

describe("normalize", () => {
  test("canonicalizes case-insensitively, then by containment; drops unmatched", () => {
    expect(canonicalizeLabel("FRUIT", LABELS)).toBe("fruit");
    expect(canonicalizeLabel("label: vehicle (road)", LABELS)).toBe("vehicle");
    expect(canonicalizeLabel("spaceship", LABELS)).toBeNull();
    expect(canonicalizeLabel(" open  label ")).toBe("open label"); // no closed set: pass through
  });

  test("containment must be unambiguous and long enough", () => {
    expect(canonicalizeLabel("a", LABELS)).toBeNull(); // too short to contain-match
    expect(canonicalizeLabel("a", ["a", "b"])).toBe("a"); // exact still wins
    const diseases = ["peptic ulcer disease", "ulcerative colitis"];
    expect(canonicalizeLabel("peptic ulcer", diseases)).toBe("peptic ulcer disease");
    expect(canonicalizeLabel("ulcer", diseases)).toBeNull(); // matches both -> ambiguous
    expect(canonicalizeLabel("盗窃", ["盗窃罪", "诈骗罪"])).toBe("盗窃罪"); // 2-char CJK allowed
  });

  test("describeRawSpec counts builder output before filtering; describeSpec after", () => {
    const raw = {
      labels: {
        Fruit: { cues: ["a", "a", 3], distinguish: [["vehicle", "r"]] },
        ghost: { cues: ["x"] },
      },
      exemplars: [0, 999, null],
      rules: ["r", "r"],
    };
    expect(describeRawSpec(raw)).toEqual({
      labels: 2,
      cues: 4,
      distinguish: 1,
      exemplars: 3,
      rules: 2,
    });
    expect(describeSpec(normalizeSpec(raw, { closedLabels: LABELS }))).toEqual({
      labels: 1,
      cues: 1,
      distinguish: 1,
      exemplars: 2,
      rules: 1,
    });
  });

  test("applies Table C.2 caps and drops unknown labels and self/unknown distinguish targets", () => {
    const raw = {
      labels: {
        Fruit: {
          cues: Array.from({ length: 20 }, (_, i) => `cue ${i} ${"x".repeat(300)}`),
          distinguish: [
            { against: "fruit", rule: "self" },
            { against: "ghost", rule: "nope" },
          ],
        },
        ghost: { cues: ["x"] },
      },
      exemplars: [0, 0, "2", null, "", true],
      rules: Array.from({ length: 20 }, (_, i) => `rule ${i}`),
    };
    const spec = normalizeSpec(raw, { closedLabels: LABELS });
    expect(Object.keys(spec.labels)).toEqual(["fruit"]);
    expect(spec.labels.fruit!.cues).toHaveLength(12);
    expect(spec.labels.fruit!.cues[0]!.length).toBeLessThanOrEqual(200);
    expect(spec.labels.fruit!.distinguish).toEqual([]);
    expect(spec.exemplars).toEqual([0, 2]); // null/""/true must not coerce to 0/0/1
    expect(spec.rules).toHaveLength(12);
  });

  test("accepts array-of-objects labels and tuple distinguish; hash ignores key order", () => {
    const loose = normalizeSpec(
      {
        labels: [
          { label: "Fruit", cues: ["sweet"], distinguish: [["vehicle", "eaten vs driven"]] },
        ],
        exemplars: [],
        rules: [],
      },
      { closedLabels: LABELS },
    );
    expect(loose.labels.fruit).toEqual({
      cues: ["sweet"],
      distinguish: [{ against: "vehicle", rule: "eaten vs driven" }],
    });
    const reordered: KgSpec = {
      rules: SPEC.rules,
      exemplars: [...SPEC.exemplars].reverse(),
      labels: { tool: SPEC.labels.tool!, fruit: SPEC.labels.fruit!, vehicle: SPEC.labels.vehicle! },
    };
    expect(hashSpec(normalizeSpec(reordered))).toBe(hashSpec(normalizeSpec(SPEC)));
  });
});

describe("compiler (Levi incidence graph)", () => {
  test("binds exemplars to their recorded label(s), ignoring builder labels", () => {
    const multi: LabeledRecord[] = [
      { index: 0, text: "Classify: a b END", label: ["fruit", "tool"] },
      ...train.slice(1),
    ];
    const graph = compileSpec(
      { labels: { vehicle: { cues: ["x"], distinguish: [] } }, exemplars: [0, 999], rules: [] },
      multi,
      { closedLabels: LABELS },
    );
    const exId = entityIdFor("example", "a b");
    expect(graph.hasNode(exId)).toBe(true);
    const labelsOfEx = graph
      .neighbors(exId)
      .flatMap((hid) => graph.neighbors(hid))
      .filter((id) => id !== exId && graph.getNodeAttribute(id, "kind") === "entity")
      .map((id) => (graph.getNodeAttributes(id) as { text: string }).text)
      .sort();
    expect(labelsOfEx).toEqual(["fruit", "tool"]); // one hyperedge per atomic label; never "vehicle"; 999 dropped
  });

  test("dedupes nodes and merges duplicate hyperedges (frequency++, mean confidence)", () => {
    const dup: KgSpec = {
      labels: {
        fruit: {
          cues: ["Sweet  Thing", "sweet thing"],
          distinguish: [{ against: "vehicle", rule: "same rule" }],
        },
        vehicle: { cues: [], distinguish: [{ against: "fruit", rule: "Same  rule" }] },
      },
      exemplars: [],
      rules: [],
    };
    const graph = compile(dup);
    const clusters = graph.filterNodes(
      (_id, a) => a.kind === "hyperedge" && a.edgeType === "confusion_cluster",
    );
    expect(clusters).toHaveLength(1);
    const attr = graph.getNodeAttributes(clusters[0]!) as { frequency: number; confidence: number };
    expect(attr.frequency).toBe(2);
    expect(attr.confidence).toBeCloseTo(1);
    expect(
      graph.filterNodes((_id, a) => a.kind === "entity" && a.nodeType === "concept"),
    ).toHaveLength(1);
  });

  test("is deterministic, persists shared affixes, and round-trips through export/from", () => {
    const a = compile();
    const b = compile(structuredClone(SPEC));
    expect(JSON.stringify(serializeHypergraph(a))).toBe(JSON.stringify(serializeHypergraph(b)));
    expect(a.getAttribute("sharedPrefix")).toBe("Classify: ");
    expect(a.getAttribute("sharedSuffix")).toBe(" END");
    const back = deserializeHypergraph(JSON.parse(JSON.stringify(serializeHypergraph(a))));
    expect(back.order).toBe(a.order);
    expect(back.getAttribute("specHash")).toBe(a.getAttribute("specHash"));
  });

  test("binarization projects arity>2 hyperedges onto pairs", () => {
    const g = compile();
    const bin = binarizeHypergraph(g);
    const arities = bin.filterNodes((_id, a) => a.kind === "hyperedge").map((id) => bin.degree(id));
    expect(Math.max(...arities)).toBe(2);
    expect(
      g.filterNodes((id, a) => a.kind === "hyperedge" && g.degree(id) > 2).length,
    ).toBeGreaterThan(0);
  });
});

describe("similarity", () => {
  test("affixes are literal; stripping is identical for corpus and queries", () => {
    expect(computeSharedAffixes(["abcX!", "abcY!"])).toEqual({ prefix: "abc", suffix: "!" });
    expect(computeSharedAffixes(["only"])).toEqual({ prefix: "", suffix: "" });
    expect(stripAffixes("Classify: hi END", "Classify: ", " END")).toBe("hi");
  });

  test("Eq. C.1 ranker puts the closest text first and gives 0 to disjoint text", () => {
    const entries = [
      { id: "far", text: "zebra stripes savanna" },
      { id: "near", text: "running quickly downhill" },
      { id: "mid", text: "runner quick start" },
    ];
    const ranked = createTextRanker(entries).rankAll("running quickly");
    expect(ranked[0]!.id).toBe("near");
    expect(ranked.find((r) => r.id === "far")!.score).toBe(0);
    expect(ranked.find((r) => r.id === "mid")!.score).toBeGreaterThan(0); // via 3-gram view
  });

  test("bm25 scorer ranks by term match", () => {
    const ranked = createTextRanker(
      [
        { id: "a", text: "apple orchard" },
        { id: "b", text: "diesel truck" },
      ],
      "bm25",
    ).rankAll("diesel");
    expect(ranked[0]!.id).toBe("b");
  });
});

describe("retriever + renderer", () => {
  const graph = compile();
  const query = "Classify: red apple sweet orchard END";

  test("boundary look-alikes come from gated traversal over confusion hyperedges", () => {
    const r = retrieveSubgraph(graph, query);
    expect(r.traversalUsed).toBe(true);
    const b = r.boundaryCases.find(
      (x) => x.sourceLabel === "fruit" && x.alternativeLabel === "vehicle",
    );
    expect(b?.ruleText).toContain("eaten");
    expect(b?.exemplarId).not.toBeNull();
    expect(retrieveSubgraph(graph, query, { mode: "flat" }).boundaryCases).toEqual([]);
  });

  test("skips traversal below the confusion density threshold", () => {
    const sparse = compile({
      ...SPEC,
      labels: { ...SPEC.labels, vehicle: { cues: ["engine"], distinguish: [] } },
    });
    const r = retrieveSubgraph(sparse, query);
    expect(r.confusionDensity).toBeLessThan(0.5);
    expect(r.traversalUsed).toBe(false);
    expect(r.boundaryCases).toEqual([]);
  });

  test("examples display by ascending similarity: the closest match is last", () => {
    const r = retrieveSubgraph(graph, "Classify: ripe apple orchard harvest END", { mode: "flat" });
    const out = renderSubgraph(graph, r);
    const closest = r.selectedExemplars[0]!;
    const closestText = (graph.getNodeAttributes(closest.id) as { text: string }).text;
    const caseLines = out.context.split("\n").filter((l) => l.startsWith("Case: "));
    expect(caseLines.at(-1)).toBe(`Case: ${closestText}`);
    expect(r.selectedExemplars.every((e, i, a) => i === 0 || a[i - 1]!.score >= e.score)).toBe(
      true,
    );
  });

  test("never truncates inside an item and respects the budgets", () => {
    const config = { contextBudgetChars: 520, playbookBudgetChars: 150 };
    const out = retrieveAndRender(graph, query, { config });
    expect(out.charCount).toBeLessThanOrEqual(520);
    expect(out.playbookCharCount).toBeLessThanOrEqual(150);
    for (const l of out.context.split("\n").filter((x) => x.startsWith("Case: "))) {
      expect(strippedBodies.has(l.slice("Case: ".length))).toBe(true);
    }
    expect(retrieveAndRender(graph, query).charCount).toBeLessThanOrEqual(9_000);
  });

  test("a reusable index gives the same answer as a fresh one", () => {
    const fresh = retrieveAndRender(graph, query).context;
    expect(retrieveAndRender(graph, query).context).toBe(fresh);
  });
});

describe("executor", () => {
  test("repairs fenced / python-ish JSON and keeps list answers", () => {
    expect(
      parseExecutorOutput('Sure:\n```json\n{"reasoning": "a {b}", "final_answer": "Fruit"}\n```'),
    ).toMatchObject({ reasoning: "a {b}", finalAnswer: "Fruit", parseOk: true });
    expect(
      parseExecutorOutput("{'reasoning': 'x', 'final_answer': ['fruit', 'tool'],}").finalAnswer,
    ).toBe("fruit, tool");
    expect(parseExecutorOutput("not json at all").parseOk).toBe(false);
  });

  test("parseOk means a final_answer was recovered; repaired flags non-strict JSON", () => {
    expect(parseExecutorOutput('{"reasoning": "r", "final_answer": "fruit"}')).toMatchObject({
      parseOk: true,
      repaired: false,
    });
    expect(
      parseExecutorOutput('```json\n{"reasoning": "r", "final_answer": "fruit"}\n```'),
    ).toMatchObject({ parseOk: true, repaired: true });
    expect(parseExecutorOutput("{'final_answer': 'fruit',}")).toMatchObject({
      parseOk: true,
      repaired: true,
    });
    expect(parseExecutorOutput("no json")).toMatchObject({ parseOk: false, repaired: false });
  });

  test("scorers", () => {
    expect(exactLabelScorer(" Fruit ", "fruit")).toBe(1);
    expect(exactLabelScorer("tool", "fruit")).toBe(0);
    expect(exactSetScorer("tool, fruit", ["fruit", "tool"])).toBe(1);
    expect(exactSetScorer("fruit", ["fruit", "tool"])).toBe(0);
    expect(multiLabelAtomicF1Scorer("fruit, x", ["fruit", "tool"])).toBeCloseTo(0.5);
    expect(multiLabelAtomicF1Scorer("", ["fruit"])).toBe(0);
  });

  test("an aborted outer signal stops the retry loop instead of burning every attempt", async () => {
    const ctl = new AbortController();
    let calls = 0;
    const failing: ExecutorFn = async () => {
      calls++;
      ctl.abort();
      throw new Error("boom");
    };
    await expect(
      callExecutorWithRetry(failing, "p", { maxRetries: 10, signal: ctl.signal }),
    ).rejects.toThrow();
    expect(calls).toBe(1);
  });

  test("passes deterministic call options and the abort signal to the executor", async () => {
    let seen: Parameters<ExecutorFn>[1] | undefined;
    const out = await callExecutorWithRetry(async (_p, o) => ((seen = o), "ok"), "prompt", {
      maxRetries: 0,
      timeoutMs: 1_000,
    });
    expect(out).toBe("ok");
    expect(seen?.temperature).toBe(0);
    expect(seen?.signal).toBeDefined();
  });
});

describe("crossover", () => {
  test("takes each label block from the parent with more per-label credit and keeps donor distinguish rules", () => {
    const b: KgSpec = {
      labels: {
        fruit: { cues: ["B-cue"], distinguish: [{ against: "tool", rule: "B rule" }] },
        extra: { cues: ["e"], distinguish: [] },
      },
      exemplars: [5],
      rules: ["B"],
    };
    const child = crossoverSpecs(SPEC, b, new Map([["fruit", 0]]), new Map([["fruit", 1]]), {
      closedLabels: [...LABELS, "extra"],
    });
    expect(child.labels.fruit!.cues).toEqual(["B-cue"]);
    expect(child.labels.fruit!.distinguish.map((d) => d.rule)).toContain(
      "fruit is eaten, vehicles are driven",
    ); // donor rule imported
    expect(child.labels.vehicle).toEqual(SPEC.labels.vehicle);
    expect(child.labels.extra).toBeDefined();
    expect(child.exemplars).toContain(5);
    const keepA = crossoverSpecs(SPEC, b, new Map([["fruit", 1]]), new Map([["fruit", 0]]), {
      closedLabels: [...LABELS, "extra"],
    });
    expect(keepA.labels.fruit!.cues).toEqual(SPEC.labels.fruit!.cues);
  });

  test("selects the pair whose per-item wins overlap least", () => {
    const c = (h: string) => ({ specHash: h }) as EvaluatedCandidate;
    const scores = new Map([
      [
        "a",
        new Map([
          [1, 1],
          [2, 1],
          [3, 0],
        ]),
      ],
      [
        "b",
        new Map([
          [1, 1],
          [2, 1],
          [3, 0],
        ]),
      ],
      [
        "c",
        new Map([
          [1, 0],
          [2, 0],
          [3, 1],
        ]),
      ],
    ]);
    const pair = selectLeastOverlappingPair([c("a"), c("b"), c("c")], scores, [1, 2, 3]);
    expect(pair?.map((x) => x.specHash)).toContain("c");
  });
});

describe("archive", () => {
  const cand = (h: string) => ({ specHash: h }) as EvaluatedCandidate;
  const cache = (rows: Record<string, number[]>) =>
    new Map(
      Object.entries(rows).map(([h, s]) => [
        h,
        new Map(
          s.map((v, i) => [i, { score: v, predicted: "", contextChars: 0, goldInContext: false }]),
        ),
      ]),
    );

  test("falls back to the dominant candidate, not the first evaluated, when no candidate is a unique winner", () => {
    const c = cache({ B: [1, 1, 0], C: [0, 0, 1], A: [1, 1, 1] });
    expect(
      updateArchive([cand("B"), cand("C"), cand("A")], c, [0, 1, 2]).map((x) => x.specHash),
    ).toEqual(["A"]);
  });

  test("keeps a dominant candidate alongside a unique-item specialist", () => {
    const c = cache({ B: [1, 1, 0, 0], C: [0, 0, 1, 0], A: [1, 1, 1, 0], D: [0, 0, 0, 1] });
    expect(
      updateArchive([cand("B"), cand("C"), cand("A"), cand("D")], c, [0, 1, 2, 3]).map(
        (x) => x.specHash,
      ),
    ).toEqual(["A", "D"]);
  });

  test("keeps every candidate when none dominates, and unique winners when they exist", () => {
    expect(
      updateArchive([cand("X"), cand("Y")], cache({ X: [1, 1], Y: [1, 1] }), [0, 1]).map(
        (x) => x.specHash,
      ),
    ).toEqual(["X", "Y"]);
    expect(
      updateArchive([cand("X"), cand("Y")], cache({ X: [1, 0], Y: [0, 1] }), [0, 1]).map(
        (x) => x.specHash,
      ),
    ).toEqual(["X", "Y"]);
    expect(
      updateArchive([cand("X"), cand("Y")], cache({ X: [1, 1], Y: [0, 1] }), [0, 1]).map(
        (x) => x.specHash,
      ),
    ).toEqual(["X"]);
  });
});

describe("search", () => {
  const val: LabeledRecord[] = Array.from({ length: 40 }, (_, i) => ({
    index: 1000 + i,
    text: `Classify: val item ${i} [gold:${LABELS[i % 3]}] END`,
    label: LABELS[i % 3]!,
  }));

  // Oracle executor: right answer iff the rendered memory contains the magic cue.
  const executor: ExecutorFn = async (prompt) => {
    const gold = /\*\*Problem:\*\*\n.*\[gold:(\w+)\]/.exec(prompt)![1]!;
    const answer = prompt.includes("MAGIC") ? gold : LABELS[(LABELS.indexOf(gold) + 1) % 3]!;
    return JSON.stringify({ reasoning: "", final_answer: answer });
  };
  const withMagic = (s: KgSpec, only = false): KgSpec => ({
    ...s,
    labels: Object.fromEntries(
      Object.entries(s.labels).map(([k, v]) => [
        k,
        { ...v, cues: only ? ["MAGIC"] : [...v.cues, "MAGIC"] },
      ]),
    ),
  });
  const run = (
    builder: BuilderFn,
    extra: Partial<Parameters<typeof runEvolutionarySearch>[0]> = {},
  ) =>
    runEvolutionarySearch({
      trainRecords: train,
      validationRecords: val,
      closedLabels: LABELS,
      seed: 7,
      builder,
      executor,
      scorer: exactLabelScorer,
      config: { executorMaxRetries: 0 },
      ...extra,
    });

  test("folds partition V deterministically with kappa = min(25, floor(|V|/2))", () => {
    const folds = partitionValidationFolds(val, 7);
    expect(folds.map((f) => f.length)).toEqual([20, 20]);
    expect(
      folds
        .flat()
        .map((r) => r.index)
        .sort(),
    ).toEqual(val.map((r) => r.index).sort());
    expect(partitionValidationFolds(val, 7).map((f) => f.map((r) => r.index))).toEqual(
      folds.map((f) => f.map((r) => r.index)),
    );
    expect(partitionValidationFolds(val.slice(0, 3), 1).map((f) => f.length)).toEqual([1, 1, 1]);
    expect(computeShrunkMean([1, 1], 0.5, 8)).toBeCloseTo((2 + 4) / 10);
  });

  test("only F0 failures and train records reach the builder; the magic mutation is promoted, then compressed", async () => {
    const requests: Array<Parameters<BuilderFn>[0]> = [];
    const builder: BuilderFn = async (req) => {
      requests.push(req);
      if (req.operator === "build")
        return [{ ...SPEC, rules: [`directive ${req.directiveIndex}`] }];
      if (req.operator === "mutate") return [withMagic(req.parentSpec!)];
      return [withMagic(req.parentSpec!, true)];
    };
    const result = await run(builder);

    const f0 = new Set(partitionValidationFolds(val, 7)[0]!.map((r) => r.index));
    const failureIdx = requests.flatMap((r) => r.failurePack?.failures.map((f) => f.index) ?? []);
    expect(failureIdx.length).toBeGreaterThan(0);
    expect(failureIdx.every((i) => f0.has(i))).toBe(true);
    expect(requests.every((r) => r.trainRecords.every((t) => t.index < 1000))).toBe(true);

    expect(requests.some((r) => r.operator === "mutate")).toBe(true);
    expect(requests.some((r) => r.operator === "compress")).toBe(true);
    expect(result.winnerRawValScore).toBe(1);
    expect(result.winner.lineage.operator).toBe("compress");
    expect(result.spentEvaluations).toBeLessThanOrEqual(result.budget);
  });

  test("a builder that keeps returning nothing ends after maxStaleGenerations", async () => {
    let mutates = 0;
    const builder: BuilderFn = async (req) => {
      if (req.operator === "build")
        return (req.directiveIndex ?? 0) < 2
          ? [{ ...SPEC, rules: [`d${req.directiveIndex}`] }]
          : [];
      if (req.operator === "mutate") mutates++;
      return [];
    };
    const result = await run(builder, { config: { executorMaxRetries: 0, crossoverProb: 0 } });
    expect(mutates).toBe(3);
    expect(result.winner.lineage.operator).toBe("build");
  });

  test("a spent budget stops the search and still returns the fully evaluated best", async () => {
    const result = await run(async () => [SPEC], {
      config: { executorMaxRetries: 0, budgetMultiplier: 1.1 },
    });
    expect(result.budget).toBeCloseTo(44);
    expect(result.spentEvaluations).toBeLessThanOrEqual(44);
    expect(result.winner.fullyEvaluated).toBe(true);
  });

  test("leftover budget never completes a candidate that failed screening", async () => {
    let mutates = 0;
    const builder: BuilderFn = async (req) => {
      if (req.operator === "build")
        return (req.directiveIndex ?? 0) < 2
          ? [{ ...SPEC, rules: [`d${req.directiveIndex}`] }]
          : [];
      return ++mutates === 1 ? [{ ...req.parentSpec!, rules: ["other"] }] : []; // fails screening: no MAGIC, delta 0
    };
    // budget 3*40 = 120: seeds 80 + one 10-item screen = 90; the other 30 would exactly finish the rejected candidate
    const result = await run(builder, {
      config: { executorMaxRetries: 0, crossoverProb: 0, budgetMultiplier: 3 },
    });
    expect(result.spentEvaluations).toBe(90);
  });

  test("leftover budget completes the strongest screening survivor, not the shortest", async () => {
    // Correct iff MAGIC is in memory; odd items additionally need MAGICX. So MAGIC-only specs are half right.
    const graded: ExecutorFn = async (prompt) => {
      const [, n, gold] = /\*\*Problem:\*\*\n.*val item (\d+) \[gold:(\w+)\]/.exec(prompt)!;
      const ok = prompt.includes("MAGIC") && (Number(n) % 2 === 0 || prompt.includes("MAGICX"));
      return JSON.stringify({
        reasoning: "",
        final_answer: ok ? gold : LABELS[(LABELS.indexOf(gold!) + 1) % 3],
      });
    };
    const withCues = (s: KgSpec, cues: string[]): KgSpec => ({
      ...s,
      labels: Object.fromEntries(Object.entries(s.labels).map(([k, v]) => [k, { ...v, cues }])),
    });
    const builder: BuilderFn = async (req) => {
      if (req.operator === "build") return [{ ...SPEC, rules: [`d${req.directiveIndex}`] }];
      const p = req.parentSpec!;
      // weak-but-shortest first, so a shortest-wins tie-break would pick it
      return [
        withCues(p, ["MAGIC"]),
        withCues(p, ["MAGICX", "extra padding cue"]),
        withCues(p, ["MAGICX"]),
      ];
    };
    // budget 5*40 = 200: seeds 80 + three 10-item screens + best's 30-item climb = 140; 60 left, enough to finish one runner-up
    const result = await run(builder, {
      maxBuilderCalls: 3,
      executor: graded,
      config: { executorMaxRetries: 0, crossoverProb: 0, budgetMultiplier: 5 },
    });
    expect(result.spentEvaluations).toBe(170);
    // both all-correct candidates are non-dominated; the half-right one would have been dominated
    expect(result.archive).toHaveLength(2);
  });

  test("screen size shrinks to F0 on small validation slices, so every proposal gets screened", async () => {
    const small = val.slice(0, 10); // kappa = 5 < minibatchSize 10
    let sawOther = false;
    const spy: ExecutorFn = async (prompt, o) => {
      if (prompt.includes("- other")) sawOther = true;
      return executor(prompt, o);
    };
    let mutates = 0;
    const builder: BuilderFn = async (req) => {
      if (req.operator === "build") return [{ ...SPEC, rules: [`d${req.directiveIndex}`] }];
      return ++mutates === 1
        ? [withMagic(req.parentSpec!), { ...req.parentSpec!, rules: ["other"] }]
        : [];
    };
    // budget 3*10 = 30: seeds use 20, leaving 10 = exactly two 5-item screens
    await run(builder, {
      validationRecords: small,
      executor: spy,
      config: { executorMaxRetries: 0, crossoverProb: 0, budgetMultiplier: 3 },
    });
    expect(sawOther).toBe(true);
  });

  test("the cancellation signal reaches the builder and a cancelled search returns its best candidate", async () => {
    const ctl = new AbortController();
    const seen: Array<AbortSignal | undefined> = [];
    const builder: BuilderFn = async (req) => {
      seen.push(req.signal);
      if (req.operator === "build") return [{ ...SPEC, rules: [`d${req.directiveIndex}`] }];
      ctl.abort(); // user cancels during the first mutation
      return [withMagic(req.parentSpec!)];
    };
    const result = await run(builder, { signal: ctl.signal });
    expect(seen.every((s) => s === ctl.signal)).toBe(true);
    expect(result.winner.fullyEvaluated).toBe(true);
    expect(result.winner.lineage.operator).toBe("build");
  });

  test("diagnostics expose spec survival, hallucinated exemplars, the density gate and parse rates", async () => {
    const sloppy: ExecutorFn = async (prompt, o) => {
      const strict = await executor(prompt, o);
      return "```json\n" + strict + "\n```"; // fenced: parsed, but repaired
    };
    const noisy: KgSpec = {
      ...SPEC,
      exemplars: [...SPEC.exemplars, 777],
      labels: { ...SPEC.labels, ghost: { cues: ["gone"], distinguish: [] } } as KgSpec["labels"],
    };
    const result = await run(
      async (req) =>
        req.operator === "build" ? [{ ...noisy, rules: [`d${req.directiveIndex}`] }] : [],
      {
        executor: sloppy,
        maxBuilderCalls: 2,
        config: { executorMaxRetries: 0, budgetMultiplier: 2 },
      },
    );
    const d = result.diagnostics;
    expect(d.executor).toEqual({ calls: 80, parsed: 80, repaired: 80, unparsedSamples: [] });
    expect(d.builder).toMatchObject({ calls: 2, proposed: 2, duplicates: 0 });
    expect(d.builder.turns.map((t) => [t.operator, t.returned])).toEqual([
      ["build", 1],
      ["build", 1],
    ]);
    expect(d.traversal.scored).toBe(80);
    expect(d.traversal.fired).toBeGreaterThan(0); // SPEC density 2/3 clears the 0.5 gate
    const c = d.candidates[0]!;
    expect(c.raw.labels).toBe(4);
    expect(c.normalized.labels).toBe(3); // "ghost" is not in the closed label set
    expect(c.normalized.exemplars - c.compiledExemplars).toBe(1); // index 777 is not in train
    expect(c.confusionDensity).toBeCloseTo(2 / 3);
    expect(c.executorCalls).toBe(40);
    // A fully evaluated candidate has scores on both folds, and the folds partition V.
    expect(c.f0.items + c.vSel.items).toBe(40);
    expect(c.f0.score).not.toBeNull();
    expect(c.vSel.score).not.toBeNull();
  });

  test("variantsPerMutate asks the builder for that many variants and screens no more", async () => {
    const asked: Array<number | undefined> = [];
    const builder: BuilderFn = async (req) => {
      if (req.operator === "build") return [{ ...SPEC, rules: [`d${req.directiveIndex}`] }];
      asked.push(req.variantCount);
      const p = req.parentSpec!;
      // Over-delivers: a builder that ignores the count must not get extra proposals screened.
      return [
        { ...p, rules: ["a"] },
        { ...p, rules: ["b"] },
        { ...p, rules: ["c"] },
      ];
    };
    const result = await run(builder, {
      maxBuilderCalls: 3,
      config: {
        executorMaxRetries: 0,
        crossoverProb: 0,
        budgetMultiplier: 6,
        variantsPerMutate: 1,
      },
    });
    expect(asked).toEqual([1]);
    expect(result.diagnostics.builder.proposed).toBe(3); // 2 seeds + 1 variant
    await expect(run(builder, { config: { variantsPerMutate: 0 } })).rejects.toThrow(
      /variantsPerMutate/,
    );
  });

  test("smoke recipe budget: 3|V| cannot promote a mutation, 4|V| can (2 seeds + 3 screens + 1 climb)", async () => {
    const small = val.slice(0, 20); // kappa = 10: screens cost 10, a climb after the screen costs 10
    const builder: BuilderFn = async (req) => {
      if (req.operator === "build") return [{ ...SPEC, rules: [`d${req.directiveIndex}`] }];
      const p = req.parentSpec!;
      return [withMagic(p), { ...p, rules: ["x"] }, { ...p, rules: ["y"] }];
    };
    const at = (m: number) =>
      run(builder, {
        validationRecords: small,
        config: { executorMaxRetries: 0, crossoverProb: 0, budgetMultiplier: m },
      });
    const three = await at(3);
    expect(three.winner.lineage.operator).toBe("build");
    const four = await at(4);
    expect(four.winner.lineage.operator).toBe("mutate");
    expect(four.spentEvaluations).toBe(80);
  });

  test("executor calls run concurrently up to the limit and never overshoot the budget", async () => {
    let inFlight = 0;
    let peak = 0;
    const slow: ExecutorFn = async (prompt, o) => {
      inFlight++;
      peak = Math.max(peak, inFlight);
      for (let i = 0; i < 5; i++) await Promise.resolve(); // yield so queued calls can start; no wall clock
      inFlight--;
      return executor(prompt, o);
    };
    // budget 1.5*40 = 60: seed 1 (40) fits, seed 2 can only get 20 of its 40 items
    const result = await run(
      async (req) =>
        req.operator === "build" ? [{ ...SPEC, rules: [`d${req.directiveIndex}`] }] : [],
      {
        executor: slow,
        executorConcurrency: 6,
        config: { executorMaxRetries: 0, budgetMultiplier: 1.5 },
      },
    );
    expect(peak).toBeGreaterThan(1);
    expect(peak).toBeLessThanOrEqual(6);
    expect(result.spentEvaluations).toBe(60);
    expect(result.diagnostics.executor.calls).toBe(60);
  });

  test("diagnostics keep samples of replies that could not be parsed", async () => {
    const mute: ExecutorFn = async () => "I cannot classify this.";
    const result = await run(
      async (req) =>
        req.operator === "build" ? [{ ...SPEC, rules: [`d${req.directiveIndex}`] }] : [],
      {
        executor: mute,
        maxBuilderCalls: 2,
        config: { executorMaxRetries: 0, budgetMultiplier: 2 },
      },
    );
    expect(result.diagnostics.executor.parsed).toBe(0);
    expect(result.diagnostics.executor.unparsedSamples).toEqual(
      Array(3).fill("I cannot classify this."),
    );
  });

  test("a fatal builder error (e.g. missing credentials) stops the search instead of being skipped", async () => {
    let calls = 0;
    const builder: BuilderFn = async () => {
      calls++;
      throw Object.assign(new Error("builder subprocess has no API key"), { fatal: true });
    };
    await expect(run(builder)).rejects.toThrow(/no API key/);
    expect(calls).toBe(1);
  });

  test("a failing builder turn costs a generation, not the search; progress carries a diagnostics snapshot", async () => {
    const events: Array<{ message: string; calls: number }> = [];
    const builder: BuilderFn = async (req) => {
      if (req.operator === "build") return [{ ...SPEC, rules: [`d${req.directiveIndex}`] }];
      throw new Error("pi exited 1");
    };
    const result = await run(builder, {
      onProgress: (p) => events.push({ message: p.message, calls: p.diagnostics!.executor.calls }),
    });
    const failed = result.diagnostics.builder.turns.filter((t) => t.error);
    expect(failed.length).toBeGreaterThan(0);
    expect(failed[0]).toMatchObject({ operator: "mutate", returned: 0, error: "pi exited 1" });
    expect(result.winner.lineage.operator).toBe("build");
    expect(events.some((e) => e.message.startsWith("builder mutate failed"))).toBe(true);
    expect(events.at(-1)!.calls).toBeGreaterThanOrEqual(80);
  });

  test("cancelling before any candidate is evaluated reports cancellation, not a builder problem", async () => {
    const ctl = new AbortController();
    ctl.abort();
    await expect(run(async () => [SPEC], { signal: ctl.signal })).rejects.toThrow(/cancelled/);
  });

  test("maxBuilderCalls caps builder invocations", async () => {
    let calls = 0;
    const builder: BuilderFn = async (req) => {
      calls++;
      return req.operator === "build"
        ? [{ ...SPEC, rules: [`d${req.directiveIndex}`] }]
        : [withMagic(req.parentSpec!)];
    };
    await run(builder, { maxBuilderCalls: 3 });
    expect(calls).toBeLessThanOrEqual(3);
  });

  test("no fresh restart build when the remaining budget cannot screen it", async () => {
    const freshBuilds: number[] = [];
    let mutates = 0;
    const builder: BuilderFn = async (req) => {
      if (req.operator === "build") {
        if ((req.directiveIndex ?? 0) >= 2) freshBuilds.push(req.directiveIndex!);
        return [{ ...SPEC, rules: [`d${req.directiveIndex}`] }];
      }
      mutates++;
      if (mutates === 1) return []; // gen 1: nothing proposed, so gen 2 would normally restart
      return [withMagic(req.parentSpec!), { ...withMagic(req.parentSpec!), rules: ["other"] }];
    };
    // budget 2.5*40 = 100: two seeds use 80, leaving 20 < (2 queued + 1) * 10
    await run(builder, {
      config: { executorMaxRetries: 0, crossoverProb: 0, budgetMultiplier: 2.5 },
    });
    expect(mutates).toBeGreaterThanOrEqual(2);
    expect(freshBuilds).toEqual([]);
  });

  test("fails loudly when no candidate can be fully evaluated", async () => {
    await expect(run(async () => [])).rejects.toThrow(/no candidate was fully evaluated/);
  });
});

describe("online stream", () => {
  // 35 items: every body four times over, so each text recurs after its label was revealed.
  const stream: LabeledRecord[] = Array.from({ length: 35 }, (_, i) => ({
    index: i,
    text: train[i % train.length]!.text,
    label: train[i % train.length]!.label,
  }));

  // Lookup executor: answers with the label of a remembered case whose text equals the problem.
  const lookup: ExecutorFn = async (prompt) => {
    const problem = /\*\*Problem:\*\*\n(.*)/.exec(prompt)![1]!;
    const lines = prompt.slice(0, prompt.indexOf("**Problem:**")).split("\n");
    const at = lines.indexOf(`Case: ${problem}`);
    const answer = at < 0 ? "unknown" : lines[at + 1]!.replace(/^[^:]*:\s*/, "");
    return JSON.stringify({ reasoning: "", final_answer: answer });
  };
  const run = (extra: Partial<Parameters<typeof runOnlineStream>[0]> = {}) =>
    runOnlineStream({
      stream,
      closedLabels: LABELS,
      builder: async () => [],
      executor: lookup,
      scorer: exactLabelScorer,
      config: { executorMaxRetries: 0 },
      ...extra,
    });

  test("an item is answered before its label is revealed, and the revealed example serves the next items at once", async () => {
    const builderCalls: number[] = [];
    const res = await run({
      stream: stream.slice(0, 9 + 4),
      // Longer than the stream, so no builder turn can be what makes the repeats answerable.
      config: { executorMaxRetries: 0, onlineRevisionInterval: 50 },
      builder: async (req) => {
        builderCalls.push(req.trainRecords.length);
        return [];
      },
    });
    expect(res.predictions.map((p) => p.score)).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]);
    expect(res.predictions[0]!.contextChars).toBe(0);
    expect(builderCalls).toEqual([]);
    expect(res.meanScore).toBeCloseTo(4 / 13, 10);
    expect(res.cancelled).toBe(false);
  });

  test("the builder revises every interval from revealed items only; a failed turn is retried as a build and the stream goes on", async () => {
    const calls: Array<{ operator: string; variants: number | undefined; seen: number[] }> = [];
    const res = await run({
      builder: async (req) => {
        calls.push({
          operator: req.operator,
          variants: req.variantCount,
          seen: req.trainRecords.map((r) => r.index),
        });
        if (calls.length === 1) throw new Error("boom");
        return [SPEC];
      },
    });
    expect(calls.map((c) => [c.operator, c.variants, c.seen.length])).toEqual([
      ["build", undefined, 10],
      ["build", undefined, 20],
      ["mutate", 1, 30],
    ]);
    expect(calls[2]!.seen).toEqual(stream.slice(0, 30).map((r) => r.index));
    expect(res.predictions).toHaveLength(35);
    expect(res.revisions.map((r) => [r.afterItems, r.returned, r.error])).toEqual([
      [10, 0, "boom"],
      [20, 1, undefined],
      [30, 1, undefined],
    ]);
    expect(Object.keys(res.finalSpec.labels).sort()).toEqual([...LABELS].sort());
  });

  test("a failed executor call scores its item 0 without ending the stream; a fatal builder error ends it", async () => {
    const res = await run({
      stream: stream.slice(0, 12),
      executor: async (prompt, o) => {
        if (prompt.includes(`**Problem:**\n${stream[9]!.text}`) && prompt.includes("Case:"))
          throw new Error("lane down");
        return lookup(prompt, o);
      },
    });
    expect(res.predictions).toHaveLength(12);
    expect(res.predictions[9]).toMatchObject({ score: 0, parseOk: false, error: "lane down" });
    expect(res.predictions[10]!.score).toBe(1);

    await expect(
      run({
        builder: async () => {
          throw Object.assign(new Error("no key"), { fatal: true });
        },
      }),
    ).rejects.toThrow("no key");
  });

  test("cancelling returns the items scored so far", async () => {
    const ctl = new AbortController();
    const res = await run({
      signal: ctl.signal,
      onProgress: (p) => {
        if (p.item && p.answered === 3) ctl.abort();
      },
    });
    expect(res.predictions).toHaveLength(3);
    expect(res.cancelled).toBe(true);
  });
});
