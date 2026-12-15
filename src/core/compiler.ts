import { createHash } from "node:crypto";
import { UndirectedGraph } from "graphology";
import { hashSpec, normalizeLabelValue, normalizeSpec, normalizeText } from "./normalize.js";
import { computeSharedAffixes, stripAffixes } from "./similarity.js";
import {
  resolveConfig,
  type EdgeType,
  type EntityNodeAttr,
  type HarnessConfig,
  type HyperEdgeNodeAttr,
  type KgSpec,
  type LabeledRecord,
  type LeviGraph,
  type LeviGraphAttr,
  type LeviNodeAttr,
  type NodeType,
  type SerializedHyperGraph,
} from "./types.js";

export const entityIdFor = (type: NodeType, text: string): string =>
  `${type}:${createHash("sha256")
    .update(`${type}::${normalizeText(text).toLowerCase()}`)
    .digest("hex")
    .slice(0, 16)}`;

const hyperedgeIdFor = (type: EdgeType, participantIds: readonly string[]): string => {
  const key = `${type}::${Array.from(new Set(participantIds)).sort().join("|")}`;
  return `hedge:${createHash("sha256").update(key).digest("hex").slice(0, 16)}`;
};

function upsertEntity(
  graph: LeviGraph,
  nodeType: NodeType,
  text: string,
  extra?: Partial<Omit<EntityNodeAttr, "kind" | "nodeType" | "text">>,
): string {
  const clean = normalizeText(text);
  const id = entityIdFor(nodeType, clean);
  if (graph.hasNode(id)) {
    if (extra) graph.mergeNodeAttributes(id, extra);
    return id;
  }
  graph.addNode(id, { kind: "entity", nodeType, text: clean, ...extra });
  return id;
}

function upsertHyperedge(
  graph: LeviGraph,
  edgeType: EdgeType,
  participantIds: readonly string[],
  confidence: number,
  source: string,
  split?: string,
): void {
  const unique = Array.from(new Set(participantIds));
  if (unique.length < 2) return;

  const hid = hyperedgeIdFor(edgeType, unique);
  if (graph.hasNode(hid)) {
    graph.updateNodeAttributes(hid, (prev) => {
      const e = prev as HyperEdgeNodeAttr;
      const nextFreq = e.frequency + 1;
      return {
        ...e,
        frequency: nextFreq,
        confidence: (e.confidence * e.frequency + confidence) / nextFreq,
      };
    });
  } else {
    graph.addNode(hid, {
      kind: "hyperedge",
      edgeType,
      confidence,
      frequency: 1,
      age: 0,
      source,
      ...(split ? { split } : {}),
    });
  }

  // Explicit keys: graphology's auto-generated edge keys are process-global counters, which would make
  // the exported graph.json differ between identical compiles.
  for (const pid of unique) {
    graph.mergeEdgeWithKey(`${hid}>${pid}`, hid, pid);
  }
}

export function compileSpec(
  rawSpec: KgSpec,
  trainRecords: readonly LabeledRecord[],
  opts?: {
    closedLabels?: readonly string[];
    config?: Partial<HarnessConfig>;
    source?: string;
    split?: string;
  },
): LeviGraph {
  const cfg = resolveConfig(opts?.config);
  const spec = normalizeSpec(rawSpec, { closedLabels: opts?.closedLabels, config: cfg });
  const { prefix: sharedPrefix, suffix: sharedSuffix } = computeSharedAffixes(
    trainRecords.map((r) => r.text),
  );

  const graph: LeviGraph = new UndirectedGraph<
    LeviNodeAttr,
    Record<string, never>,
    LeviGraphAttr
  >();
  graph.mergeAttributes({ specHash: hashSpec(spec), sharedPrefix, sharedSuffix });

  const source = opts?.source ?? "builder";
  const split = opts?.split ?? "train";

  for (const [labelName, block] of Object.entries(spec.labels)) {
    const labelId = upsertEntity(graph, "label", labelName);

    if (block.cues.length > 0) {
      const cueIds = block.cues.map((c) => upsertEntity(graph, "concept", c));
      upsertHyperedge(
        graph,
        "supports_label",
        [labelId, ...cueIds],
        cfg.cueEdgeConfidence,
        `${source}:cues`,
        split,
      );
    }

    for (const d of block.distinguish) {
      const otherId = upsertEntity(graph, "label", d.against);
      const errId = upsertEntity(graph, "error_pattern", d.rule);
      upsertHyperedge(
        graph,
        "confusion_cluster",
        [labelId, otherId, errId],
        cfg.confusionEdgeConfidence,
        `${source}:distinguish`,
        split,
      );
    }
  }

  const byIndex = new Map(trainRecords.map((r) => [r.index, r]));
  for (const idx of spec.exemplars) {
    const rec = byIndex.get(idx);
    if (!rec) continue;
    const atomicLabels = normalizeLabelValue(rec.label);
    if (!atomicLabels.length) continue;

    const exId = upsertEntity(
      graph,
      "example",
      stripAffixes(rec.text, sharedPrefix, sharedSuffix),
      {
        trainIndex: rec.index,
        rawText: rec.text,
        labels: atomicLabels,
      },
    );
    for (const lbl of atomicLabels) {
      const lblId = upsertEntity(graph, "label", lbl);
      upsertHyperedge(
        graph,
        "supports_label",
        [exId, lblId],
        cfg.exemplarEdgeConfidence,
        `${source}:exemplar`,
        split,
      );
    }
  }

  for (const rule of spec.rules) upsertEntity(graph, "lesson", rule);
  return graph;
}

export const serializeHypergraph = (graph: LeviGraph): SerializedHyperGraph => graph.export();
export const deserializeHypergraph = (json: SerializedHyperGraph): LeviGraph =>
  UndirectedGraph.from<LeviNodeAttr, Record<string, never>, LeviGraphAttr>(json);

export function computeConfusionDensity(graph: LeviGraph): number {
  let labels = 0;
  let clusters = 0;
  graph.forEachNode((_id, attr) => {
    if (attr.kind === "entity" && attr.nodeType === "label") labels++;
    else if (attr.kind === "hyperedge" && attr.edgeType === "confusion_cluster") clusters++;
  });
  return labels > 0 ? clusters / labels : 0;
}

/** Section 6.2 counterfactual: project hyperedges of arity > 2 onto pairwise edges. */
export function binarizeHypergraph(graph: LeviGraph): LeviGraph {
  const out: LeviGraph = new UndirectedGraph<LeviNodeAttr, Record<string, never>, LeviGraphAttr>();
  out.mergeAttributes(graph.getAttributes());

  graph.forEachNode((id, attr) => {
    if (attr.kind === "entity") out.addNode(id, { ...attr });
  });

  graph.forEachNode((id, attr) => {
    if (attr.kind !== "hyperedge") return;
    const members = graph.neighbors(id);
    if (members.length <= 2) {
      upsertHyperedge(out, attr.edgeType, members, attr.confidence, attr.source, attr.split);
      return;
    }
    for (let i = 0; i < members.length; i++) {
      for (let j = i + 1; j < members.length; j++) {
        upsertHyperedge(
          out,
          attr.edgeType,
          [members[i]!, members[j]!],
          attr.confidence,
          attr.source,
          attr.split,
        );
      }
    }
  });
  return out;
}

/** Appendix A.2 online streaming helper: insert one revealed labeled example in place on a copy. */
export function addOnlineExample(
  graph: LeviGraph,
  rec: LabeledRecord,
  confidence = 1.0,
): LeviGraph {
  const next = graph.copy();
  const { sharedPrefix, sharedSuffix } = next.getAttributes();
  const atomicLabels = normalizeLabelValue(rec.label);
  if (!atomicLabels.length) return next;

  const exId = upsertEntity(next, "example", stripAffixes(rec.text, sharedPrefix, sharedSuffix), {
    trainIndex: rec.index,
    rawText: rec.text,
    labels: atomicLabels,
  });
  for (const lbl of atomicLabels) {
    const lblId = upsertEntity(next, "label", lbl);
    upsertHyperedge(next, "supports_label", [exId, lblId], confidence, "online:exemplar", "stream");
  }
  return next;
}
