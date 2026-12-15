import { contentHash, labelsOfTrain, normalizeSpec, normText } from "./normalize.js";
import { commonPrefix, commonSuffix } from "./similarity.js";
import {
  atomicLabels,
  DEFAULTS,
  type Config,
  type EdgeType,
  type GraphEdge,
  type GraphNode,
  type HyperGraph,
  type KgSpec,
  type NodeType,
  type TrainingRecord,
} from "./types.js";

/**
 * Full pipeline for untrusted builder output: closed-label canonicalization, caps,
 * exemplar resolution against `train`, then deterministic compilation.
 * The closed inventory is `closedLabels` ∪ the labels seen in `train`.
 */
export function compileRaw(
  raw: unknown,
  train: readonly TrainingRecord[],
  opts: { closedLabels?: readonly string[]; cfg?: Config } = {},
): { spec: KgSpec; graph: HyperGraph; stats: CompileStats; warnings: string[] } {
  const cfg = opts.cfg ?? DEFAULTS;
  const closed = [...new Set([...(opts.closedLabels ?? []), ...labelsOfTrain(train)])];
  const { spec, warnings } = normalizeSpec(raw, {
    closedLabels: closed,
    trainIndices: new Set(train.map((t) => t.index)),
    cfg,
  });
  return { spec, ...compileGraph(spec, train, cfg), warnings };
}

export interface CompileStats {
  specHash: string;
  nodes: number;
  edges: number;
  labels: number;
  cues: number;
  examples: number;
  confusionEdges: number;
  unresolvedExemplars: number[];
  sharedPrefixChars: number;
  sharedSuffixChars: number;
}

/**
 * Deterministic Γ(σ, D_tr) -> hypergraph (Table C.3).
 *
 * - label node per label; concept node per cue with a supports_label edge [label, cue]
 * - example node per exemplar, bound to its RECORDED training label(s) (builder labels are never consulted)
 * - error_pattern node per distinguish rule with a confusion_cluster edge [label, against, rule]
 * - lesson node per global rule
 * - nodes dedupe by (type, normalized text); duplicate hyperedges merge by frequency++ / mean confidence
 */
export function compileGraph(
  spec: KgSpec,
  train: readonly TrainingRecord[],
  cfg: Config = DEFAULTS,
): { graph: HyperGraph; stats: CompileStats } {
  const byIndex = new Map(train.map((t) => [t.index, t] as const));
  const nodes: Record<string, GraphNode> = {};
  const edges = new Map<string, GraphEdge>();

  const addNode = (type: NodeType, text: string, meta?: Record<string, unknown>): string => {
    const id = `${type}:${contentHash([type, normText(text)], 10)}`;
    nodes[id] ??= { id, type, text, ...(meta ? { meta } : {}) };
    return id;
  };

  const addEdge = (type: EdgeType, participants: string[], confidence: number, source: string): void => {
    const key = `${type}|${[...participants].sort().join("|")}`;
    const prev = edges.get(key);
    if (prev) {
      prev.confidence = (prev.confidence * prev.frequency + confidence) / (prev.frequency + 1);
      prev.frequency += 1;
      return;
    }
    edges.set(key, {
      id: `e:${contentHash(key, 10)}`,
      type,
      nodes: participants,
      confidence,
      frequency: 1,
      age: 0,
      source,
    });
  };

  const label = (name: string): string => addNode("label", name);

  let cues = 0;
  for (const [name, block] of Object.entries(spec.labels)) {
    const l = label(name);
    for (const cue of block.cues) {
      addEdge("supports_label", [l, addNode("concept", cue)], cfg.cueEdgeConfidence, "cue");
      cues++;
    }
    for (const d of block.distinguish) {
      const pattern = addNode("error_pattern", d.rule, { labels: [name, d.against] });
      addEdge("confusion_cluster", [l, label(d.against), pattern], cfg.confusionEdgeConfidence, "distinguish");
    }
  }
  for (const rule of spec.rules) addNode("lesson", rule);

  const unresolved: number[] = [];
  const bound = new Set<string>();
  for (const idx of spec.exemplars) {
    const rec = byIndex.get(idx);
    if (!rec) {
      unresolved.push(idx);
      continue;
    }
    const ex = addNode("example", rec.text, { index: rec.index });
    bound.add(ex);
    for (const l of atomicLabels(rec.label)) addEdge("supports_label", [label(l), ex], cfg.exemplarEdgeConfidence, "exemplar");
  }

  const texts = train.map((t) => t.text);
  const sharedPrefix = commonPrefix(texts);
  const sharedSuffix = commonSuffix(texts, sharedPrefix.length);
  const edgeList = [...edges.values()];
  const specHash = contentHash({
    spec,
    exemplars: [...bound].map((id) => nodes[id]!.text),
    labels: [...new Set(Object.values(nodes).filter((n) => n.type === "label").map((n) => n.text))].sort(),
    sharedPrefix,
    sharedSuffix,
  });

  const typeCount = (t: NodeType) => Object.values(nodes).filter((n) => n.type === t).length;
  return {
    graph: { specHash, sharedPrefix, sharedSuffix, nodes, edges: edgeList },
    stats: {
      specHash,
      nodes: Object.keys(nodes).length,
      edges: edgeList.length,
      labels: typeCount("label"),
      cues,
      examples: bound.size,
      confusionEdges: edgeList.filter((e) => e.type === "confusion_cluster").length,
      unresolvedExemplars: unresolved,
      sharedPrefixChars: sharedPrefix.length,
      sharedSuffixChars: sharedSuffix.length,
    },
  };
}
