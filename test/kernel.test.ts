import { describe, expect, test } from "bun:test";
import { compileRaw } from "../src/core/compiler.js";
import { crossover } from "../src/core/crossover.js";
import { parseExecutorOutput, scoreAnswer } from "../src/core/executor.js";
import { canonicalizeLabel, normalizeSpec } from "../src/core/normalize.js";
import { render } from "../src/core/renderer.js";
import { retrieve } from "../src/core/retriever.js";
import { mulberry32 } from "../src/core/rng.js";
import { runEvolutionLoop } from "../src/core/search.js";
import { commonPrefix, commonSuffix, features, similarity, buildIdf, stripAffix } from "../src/core/similarity.js";
import { resolveConfig, type BuilderRequest, type KgSpec, type TrainingRecord } from "../src/core/types.js";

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
const train: TrainingRecord[] = BODIES.map(([label, body], i) => ({ index: i, text: `Classify: ${body} END`, label }));

const SPEC: KgSpec = {
  labels: {
    fruit: { cues: ["sweet edible produce"], distinguish: [{ against: "vehicle", rule: "fruit is eaten, vehicles are driven" }] },
    vehicle: { cues: ["engine and road"], distinguish: [{ against: "tool", rule: "vehicles carry people, tools do work" }] },
    tool: { cues: ["hand work with steel"], distinguish: [] },
  },
  exemplars: [0, 1, 2, 3, 4, 5, 6, 7, 8],
  rules: ["Prefer the label whose cues match the main noun."],
};

describe("normalize", () => {
  test("canonicalizes case-insensitively, then by containment; drops unmatched", () => {
    expect(canonicalizeLabel("FRUIT", LABELS)).toBe("fruit");
    expect(canonicalizeLabel("label: vehicle (road)", LABELS)).toBe("vehicle");
    expect(canonicalizeLabel("spaceship", LABELS)).toBeNull();
  });

  test("applies caps and drops unknown labels, bad exemplars, self-distinguish", () => {
    const raw = {
      labels: {
        Fruit: {
          cues: Array.from({ length: 20 }, (_, i) => `cue ${i} ${"x".repeat(300)}`),
          distinguish: [{ against: "fruit", rule: "self" }, { against: "ghost", rule: "nope" }],
        },
        ghost: { cues: ["x"] },
      },
      exemplars: [0, 0, 999, "2"],
      rules: Array.from({ length: 20 }, (_, i) => `rule ${i}`),
    };
    const { spec } = normalizeSpec(raw, { closedLabels: LABELS, trainIndices: new Set(train.map((t) => t.index)) });
    expect(Object.keys(spec.labels)).toEqual(["fruit"]);
    expect(spec.labels.fruit!.cues).toHaveLength(12);
    expect(spec.labels.fruit!.cues[0]!.length).toBeLessThanOrEqual(200);
    expect(spec.labels.fruit!.distinguish).toEqual([]);
    expect(spec.exemplars).toEqual([0, 2]);
    expect(spec.rules).toHaveLength(12);
  });
});

describe("compiler", () => {
  test("binds exemplars to their recorded label, ignoring builder labels", () => {
    const multi: TrainingRecord[] = [{ index: 0, text: "Classify: a b END", label: ["fruit", "tool"] }, ...train.slice(1)];
    const { graph } = compileRaw({ labels: { vehicle: { cues: ["x"] } }, exemplars: [0] }, multi, { closedLabels: LABELS });
    const ex = Object.values(graph.nodes).find((n) => n.type === "example")!;
    const labelsOfEx = graph.edges
      .filter((e) => e.type === "supports_label" && e.nodes.includes(ex.id))
      .map((e) => graph.nodes[e.nodes[0]!]!.text)
      .sort();
    expect(labelsOfEx).toEqual(["fruit", "tool"]); // one hyperedge per atomic label, never "vehicle"
  });

  test("dedupes nodes and merges duplicate hyperedges (frequency++, mean confidence)", () => {
    const dup: KgSpec = {
      labels: {
        fruit: { cues: ["Sweet  Thing", "sweet thing"], distinguish: [{ against: "vehicle", rule: "same rule" }] },
        vehicle: { cues: [], distinguish: [{ against: "fruit", rule: "same rule" }] },
      },
      exemplars: [],
      rules: [],
    };
    const { graph } = compileRaw(dup, train, { closedLabels: LABELS });
    const conf = graph.edges.filter((e) => e.type === "confusion_cluster");
    expect(conf).toHaveLength(1);
    expect(conf[0]!.frequency).toBe(2);
    expect(Object.values(graph.nodes).filter((n) => n.type === "concept")).toHaveLength(1);
  });

  test("is deterministic and persists shared affixes", () => {
    const a = compileRaw(SPEC, train, { closedLabels: LABELS }).graph;
    const b = compileRaw(structuredClone(SPEC), train, { closedLabels: LABELS }).graph;
    expect(JSON.stringify(a)).toBe(JSON.stringify(b));
    expect(a.sharedPrefix).toBe("Classify: ");
    expect(a.sharedSuffix).toBe(" END");
  });
});

describe("similarity", () => {
  test("affixes are literal and non-overlapping", () => {
    expect(commonPrefix(["abcX", "abcY"])).toBe("abc");
    expect(commonSuffix(["xzz", "yzz"], 0)).toBe("zz");
    expect(commonSuffix(["aa", "aa"], 2)).toBe("");
    expect(stripAffix("Classify: hi END", "Classify: ", " END")).toBe("hi");
  });

  test("Eq. C.1 takes the larger of word and 3-gram views", () => {
    const docs = ["running quickly", "runner quick", "zebra"].map(features);
    const idf = buildIdf(docs);
    // no shared words (stems differ) but many shared 3-grams
    expect(docs[0]!.words.has("runner")).toBe(false);
    expect(similarity(docs[0]!, docs[1]!, idf)).toBeGreaterThan(0.1);
    expect(similarity(docs[0]!, docs[2]!, idf)).toBe(0);
  });
});

describe("retriever + renderer", () => {
  const graph = compileRaw(SPEC, train, { closedLabels: LABELS }).graph;

  test("boundary look-alikes come from gated traversal over confusion hyperedges", () => {
    const r = retrieve(graph, "Classify: red apple sweet orchard END");
    expect(r.trace.traversal.ran).toBe(true);
    expect(r.boundary.length).toBeGreaterThan(0);
    expect(r.boundary[0]!.rule).toContain("eaten");
    expect(retrieve(graph, "Classify: red apple sweet orchard END", { mode: "flat" }).boundary).toEqual([]);
  });

  test("skips traversal below the confusion density threshold", () => {
    const sparse = compileRaw({ ...SPEC, labels: { ...SPEC.labels, vehicle: { cues: ["engine"], distinguish: [] } } }, train, { closedLabels: LABELS }).graph;
    const r = retrieve(sparse, "Classify: red apple sweet orchard END");
    expect(r.trace.traversal.ran).toBe(false);
    expect(r.trace.traversal.skipped).toMatch(/density/);
    expect(r.boundary).toEqual([]);
  });

  test("examples display by ascending similarity: the closest match is last", () => {
    const r = retrieve(graph, "Classify: ripe apple orchard harvest END", { mode: "flat" });
    const out = render(r);
    const closest = r.examples[0]!;
    const caseLines = out.context.split("\n").filter((l) => l.startsWith("Case: "));
    expect(caseLines.at(-1)).toBe(`Case: ${closest.text}`);
    expect(r.examples.every((e, i, a) => i === 0 || a[i - 1]!.similarity >= e.similarity)).toBe(true);
  });

  test("never truncates inside an item and respects the budget", () => {
    const cfg = resolveConfig({ contextBudgetChars: 420, playbookBudgetChars: 150 });
    const r = retrieve(graph, "Classify: red apple sweet orchard END", { cfg });
    const out = render(r, cfg);
    expect(out.chars).toBeLessThanOrEqual(420);
    const full = new Set(r.examples.map((e) => `Case: ${e.text}`));
    for (const l of out.context.split("\n").filter((x) => x.startsWith("Case: "))) expect(full.has(l)).toBe(true);
    for (const line of out.context.split("\n").filter((x) => x.startsWith("- **"))) {
      expect(r.guide.some((g) => line === `- **${g.label}**: ${g.cues.join("; ")}`)).toBe(true);
    }
  });
});

describe("executor parsing", () => {
  test("extracts JSON from fenced prose and canonicalizes labels", () => {
    const p = parseExecutorOutput('Sure:\n```json\n{"reasoning": "a {b}", "final_answer": "Fruit"}\n```', LABELS);
    expect(p).toEqual({ reasoning: "a {b}", labels: ["fruit"], parsed: true });
    expect(parseExecutorOutput("no json", LABELS).parsed).toBe(false);
    expect(parseExecutorOutput('{"final_answer": "fruit, tool"}', LABELS).labels).toEqual(["fruit", "tool"]);
  });

  test("set-F1 scoring", () => {
    expect(scoreAnswer(["a"], ["a"])).toBe(1);
    expect(scoreAnswer(["a", "b"], ["a", "c"])).toBeCloseTo(0.5);
    expect(scoreAnswer([], ["a"])).toBe(0);
  });
});

describe("crossover", () => {
  test("inherits whole label blocks from one parent each", () => {
    const b: KgSpec = { labels: { fruit: { cues: ["B-cue"], distinguish: [] }, extra: { cues: ["e"], distinguish: [] } }, exemplars: [5], rules: ["B"] };
    for (let seed = 0; seed < 10; seed++) {
      const child = crossover(SPEC, b, mulberry32(seed));
      expect([SPEC.labels.fruit!.cues[0], "B-cue"]).toContain(child.labels.fruit!.cues[0]!);
      expect(child.labels.fruit!.cues).toHaveLength(1);
      expect(child.labels.extra).toBeDefined();
      expect(child.exemplars).toContain(5);
    }
  });
});

describe("search", () => {
  // Oracle executor: right answer iff the rendered memory contains the magic cue.
  const val: TrainingRecord[] = Array.from({ length: 40 }, (_, i) => ({
    index: 1000 + i,
    text: `Classify: val item ${i} [gold:${LABELS[i % 3]}] END`,
    label: LABELS[i % 3]!,
  }));
  const executor = async (prompt: string) => {
    const gold = /\*\*Problem:\*\* .*\[gold:(\w+)\]/.exec(prompt)![1]!;
    const answer = prompt.includes("MAGIC") ? gold : LABELS[(LABELS.indexOf(gold) + 1) % 3]!;
    return JSON.stringify({ reasoning: "", final_answer: answer });
  };

  test("only F0 failures reach the builder; MAGIC mutation is promoted, then compressed", async () => {
    const requests: BuilderRequest[] = [];
    const withMagic = (s: KgSpec, only = false): KgSpec => ({
      ...s,
      labels: Object.fromEntries(
        Object.entries(s.labels).map(([k, v]) => [k, { ...v, cues: only ? ["MAGIC"] : [...v.cues, "MAGIC"] }]),
      ),
    });
    const builder = async (req: BuilderRequest) => {
      requests.push(req);
      if (req.kind === "init") return [SPEC];
      if (req.kind === "mutate") return [withMagic(req.parent)];
      return [withMagic(req.parent, true)];
    };
    const result = await runEvolutionLoop({ train, val, labels: LABELS, executor, builder }, { seed: 7 });

    const failureIdx = new Set(requests.flatMap((r) => (r.kind === "mutate" ? r.failures.map((f) => f.index) : [])));
    expect(result.folds).toEqual({ f0: 20, vsel: 20, kappa: 20 });
    expect(failureIdx.size).toBeGreaterThan(0);
    expect(failureIdx.size).toBeLessThanOrEqual(result.folds.f0);
    expect(requests.some((r) => r.kind === "mutate")).toBe(true);
    expect(requests.some((r) => r.kind === "compress")).toBe(true);
    expect(result.best.summary.vselMean).toBe(1);
    expect(result.best.summary.origin).toBe("compress");
    expect(result.spent).toBeLessThanOrEqual(result.budget);
  });

  test("a spent budget stops the search and still returns the evaluated best", async () => {
    const result = await runEvolutionLoop(
      { train, val, labels: LABELS, executor, builder: async () => [SPEC] },
      { seed: 1, budget: 45 },
    );
    expect(result.spent).toBeLessThanOrEqual(45);
    expect(result.best.summary.origin).toBe("init");
  });
});
