import { buildIdf, features, similarity, stripAffix, type Features, type Idf } from "./similarity.js";
import {
  DEFAULTS,
  type BoundaryCase,
  type Config,
  type GraphEdge,
  type HyperGraph,
  type Retrieval,
  type RetrievedExample,
  type RetrievalMode,
} from "./types.js";

interface Prepared {
  idf: Idf;
  feat: Map<string, Features>; // example (affix-stripped) and concept nodes
  exampleIds: string[];
  conceptIds: string[];
  exampleText: Map<string, string>;
  labelOrder: string[];
  labelsOf: Map<string, string[]>; // example/concept node id -> label texts
  examplesByLabel: Map<string, string[]>;
  cuesByLabel: Map<string, string[]>;
  adj: Map<string, GraphEdge[]>; // traversal adjacency (mode dependent)
  confusionEdges: number;
  rules: string[];
}

const cache = new WeakMap<HyperGraph, Map<RetrievalMode, Prepared>>();

/** Replace every n-ary hyperedge with its pairwise (binary) expansion: the "binarized" ablation. */
function binarize(edges: readonly GraphEdge[]): GraphEdge[] {
  const out: GraphEdge[] = [];
  for (const e of edges) {
    if (e.nodes.length <= 2) {
      out.push(e);
      continue;
    }
    for (let i = 0; i < e.nodes.length; i++)
      for (let j = i + 1; j < e.nodes.length; j++)
        out.push({ ...e, id: `${e.id}:${i}-${j}`, nodes: [e.nodes[i]!, e.nodes[j]!] });
  }
  return out;
}

function prepare(graph: HyperGraph, mode: RetrievalMode): Prepared {
  let perMode = cache.get(graph);
  if (!perMode) cache.set(graph, (perMode = new Map()));
  const hit = perMode.get(mode);
  if (hit) return hit;

  const nodes = Object.values(graph.nodes);
  const feat = new Map<string, Features>();
  const exampleText = new Map<string, string>();
  const exampleIds: string[] = [];
  const conceptIds: string[] = [];
  const labelOrder: string[] = [];
  const rules: string[] = [];
  for (const n of nodes) {
    if (n.type === "example") {
      const t = stripAffix(n.text, graph.sharedPrefix, graph.sharedSuffix);
      exampleText.set(n.id, t);
      feat.set(n.id, features(t));
      exampleIds.push(n.id);
    } else if (n.type === "concept") {
      feat.set(n.id, features(n.text));
      conceptIds.push(n.id);
    } else if (n.type === "label") labelOrder.push(n.text);
    else if (n.type === "lesson") rules.push(n.text);
  }

  const labelsOf = new Map<string, string[]>();
  const examplesByLabel = new Map<string, string[]>();
  const cuesByLabel = new Map<string, string[]>();
  let confusionEdges = 0;
  for (const e of graph.edges) {
    if (e.type === "confusion_cluster") confusionEdges++;
    if (e.type !== "supports_label") continue;
    const labels = e.nodes.filter((id) => graph.nodes[id]?.type === "label").map((id) => graph.nodes[id]!.text);
    for (const id of e.nodes) {
      const n = graph.nodes[id];
      if (n?.type !== "example" && n?.type !== "concept") continue;
      labelsOf.set(id, [...(labelsOf.get(id) ?? []), ...labels]);
      for (const l of labels) {
        const m = n.type === "example" ? examplesByLabel : cuesByLabel;
        const k = n.type === "example" ? id : n.text;
        const list = m.get(l) ?? [];
        if (!list.includes(k)) list.push(k);
        m.set(l, list);
      }
    }
  }

  const adj = new Map<string, GraphEdge[]>();
  for (const e of mode === "binarized" ? binarize(graph.edges) : graph.edges)
    for (const id of e.nodes) (adj.get(id) ?? adj.set(id, []).get(id)!).push(e);

  const p: Prepared = {
    idf: buildIdf([...feat.values()]),
    feat,
    exampleIds,
    conceptIds,
    exampleText,
    labelOrder,
    labelsOf,
    examplesByLabel,
    cuesByLabel,
    adj,
    confusionEdges,
    rules,
  };
  perMode.set(mode, p);
  return p;
}

/** Eq. (C.2) qualifier weight of a hyperedge: confidence, log-frequency boost, age decay. */
function edgeQualifier(e: GraphEdge): number {
  return (e.confidence * (1 + Math.log(Math.max(1, e.frequency)))) / (1 + e.age);
}

/**
 * Alg. C.1 traversal: BFS from the seeds, up to `maxHops` hops. Hop j admits edges
 * ranked by (frontier weight × qualifier) until the cumulative count reaches ⌈B_E·(j+1)/H⌉.
 */
function traverse(
  p: Prepared,
  seeds: Map<string, number>,
  cfg: Config,
): { visited: Array<{ edge: GraphEdge; score: number }>; hops: Array<{ hop: number; cap: number; admitted: number }> } {
  const reached = new Set(seeds.keys());
  let frontier = new Map(seeds);
  const visited = new Map<string, { edge: GraphEdge; score: number }>();
  const hops: Array<{ hop: number; cap: number; admitted: number }> = [];

  for (let j = 0; j < cfg.maxHops && frontier.size > 0; j++) {
    const cap = Math.ceil((cfg.hyperedgeBudget * (j + 1)) / cfg.maxHops);
    const cand = new Map<string, { edge: GraphEdge; score: number }>();
    for (const [id, w] of frontier)
      for (const e of p.adj.get(id) ?? []) {
        if (visited.has(e.id)) continue;
        const c = cand.get(e.id) ?? { edge: e, score: 0 };
        c.score += w * edgeQualifier(e);
        cand.set(e.id, c);
      }
    const ranked = [...cand.values()].sort((a, b) => b.score - a.score || (a.edge.id < b.edge.id ? -1 : 1));
    const next = new Map<string, number>();
    let admitted = 0;
    for (const c of ranked) {
      if (visited.size >= cap) break;
      visited.set(c.edge.id, c);
      admitted++;
      for (const n of c.edge.nodes) if (!reached.has(n)) next.set(n, Math.max(next.get(n) ?? 0, c.score));
    }
    for (const n of next.keys()) reached.add(n);
    hops.push({ hop: j + 1, cap, admitted });
    frontier = next;
  }
  return { visited: [...visited.values()], hops };
}

export interface RetrieveOptions {
  mode?: RetrievalMode;
  cfg?: Config;
}

/** Deterministic retrieval (Alg. C.1): seeds, label voting, example selection, gated 2-hop traversal. */
export function retrieve(graph: HyperGraph, query: string, opts: RetrieveOptions = {}): Retrieval {
  const mode = opts.mode ?? "hypergraph";
  const cfg = opts.cfg ?? DEFAULTS;
  const p = prepare(graph, mode);

  const strippedQuery = stripAffix(query, graph.sharedPrefix, graph.sharedSuffix);
  const qf = features(strippedQuery);
  const sims = new Map<string, number>();
  for (const [id, f] of p.feat) sims.set(id, similarity(qf, f, p.idf));
  const sim = (id: string) => sims.get(id) ?? 0;
  const byScore = (ids: string[]) => ids.slice().sort((a, b) => sim(b) - sim(a) || (a < b ? -1 : 1));

  const exSeeds = byScore(p.exampleIds).slice(0, cfg.exemplarSeeds).filter((id) => sim(id) > 0);
  const cueSeeds = byScore(p.conceptIds).slice(0, cfg.cueSeeds).filter((id) => sim(id) > 0);

  // kNN-style label voting from the seeds.
  const votes = new Map<string, number>(p.labelOrder.map((l) => [l, 0]));
  for (const id of [...exSeeds, ...cueSeeds])
    for (const l of p.labelsOf.get(id) ?? []) votes.set(l, (votes.get(l) ?? 0) + sim(id));
  const labelRank = p.labelOrder.slice().sort((a, b) => (votes.get(b) ?? 0) - (votes.get(a) ?? 0));

  // Examples: best per covered label, globally capped; DESCENDING similarity here.
  const chosen = new Set<string>();
  for (const l of labelRank.filter((x) => p.examplesByLabel.get(x)?.length).slice(0, cfg.maxLabelsCovered))
    for (const id of byScore(p.examplesByLabel.get(l)!).slice(0, cfg.maxExemplarsPerLabel)) chosen.add(id);
  const toExample = (id: string): RetrievedExample => ({
    id,
    text: p.exampleText.get(id)!,
    labels: p.labelsOf.get(id) ?? [],
    similarity: sim(id),
  });
  const examples = byScore([...chosen]).slice(0, cfg.maxExemplarsTotal).map(toExample);

  const guide = labelRank
    .filter((l) => p.cuesByLabel.get(l)?.length)
    .slice(0, cfg.maxPlaybookLabels)
    .map((label) => ({ label, cues: p.cuesByLabel.get(label)! }));

  // Gate: confusion density per label, then traversal, then boundary cases.
  const density = p.confusionEdges / Math.max(1, p.labelOrder.length);
  const seeds = new Map<string, number>([...exSeeds, ...cueSeeds].map((id) => [id, sim(id)]));
  let skipped: string | undefined;
  if (mode === "flat") skipped = "flat mode";
  else if (density < cfg.confusionDensityThreshold) skipped = `confusion density ${density.toFixed(2)} < ${cfg.confusionDensityThreshold}`;
  else if (seeds.size === 0) skipped = "no seeds";

  let boundary: BoundaryCase[] = [];
  let hops: Array<{ hop: number; cap: number; admitted: number }> = [];
  let edgeIds: string[] = [];
  if (!skipped) {
    const t = traverse(p, seeds, cfg);
    hops = t.hops;
    edgeIds = t.visited.map((v) => v.edge.id);
    boundary = boundaryCases(graph, p, t.visited, labelRank, votes, examples, sim, mode, cfg);
    if (boundary.length === 0) skipped = "no boundary cases";
  }

  return {
    examples,
    guide,
    rules: p.rules.slice(0, cfg.maxGlobalRulesRendered),
    boundary,
    trace: {
      mode,
      strippedQuery,
      candidateLabels: labelRank.slice(0, 5).map((label) => ({ label, score: votes.get(label) ?? 0 })),
      confusionDensity: density,
      traversal: { ran: !skipped || skipped === "no boundary cases", ...(skipped ? { skipped } : {}), hops, edges: edgeIds },
    },
  };
}

function boundaryCases(
  graph: HyperGraph,
  p: Prepared,
  visited: Array<{ edge: GraphEdge; score: number }>,
  labelRank: string[],
  votes: Map<string, number>,
  examples: RetrievedExample[],
  sim: (id: string) => number,
  mode: RetrievalMode,
  cfg: Config,
): BoundaryCase[] {
  const cand = new Set(labelRank.filter((l) => (votes.get(l) ?? 0) > 0).slice(0, cfg.candidateLabelsExpanded));
  const used = new Set(examples.map((e) => e.id));
  const labelsIn = (e: GraphEdge) => e.nodes.filter((id) => graph.nodes[id]?.type === "label").map((id) => graph.nodes[id]!.text);
  const confusions = visited.filter((v) => v.edge.type === "confusion_cluster");

  const patternsFor = (a: string, b: string): string => {
    const texts = new Set<string>();
    for (const { edge } of confusions) {
      const ls = labelsIn(edge);
      const match = mode === "hypergraph" ? ls.includes(a) && ls.includes(b) : ls.includes(a) || ls.includes(b);
      if (!match) continue;
      for (const id of edge.nodes) if (graph.nodes[id]?.type === "error_pattern") texts.add(graph.nodes[id]!.text);
    }
    return [...texts].join("; ");
  };

  const out: BoundaryCase[] = [];
  const seenPairs = new Set<string>();
  for (const { edge } of confusions) {
    const ls = labelsIn(edge);
    for (const a of ls) {
      if (!cand.has(a)) continue;
      for (const b of ls) {
        if (b === a || seenPairs.has(`${a}|${b}`) || out.length >= cfg.maxBoundaryCases) continue;
        seenPairs.add(`${a}|${b}`);
        const ex = (p.examplesByLabel.get(b) ?? [])
          .filter((id) => !used.has(id))
          .sort((x, y) => sim(y) - sim(x) || (x < y ? -1 : 1))[0];
        if (!ex) continue;
        used.add(ex);
        out.push({
          label: a,
          against: b,
          rule: patternsFor(a, b),
          exampleId: ex,
          text: p.exampleText.get(ex)!,
          similarity: sim(ex),
        });
      }
    }
  }
  return out;
}
