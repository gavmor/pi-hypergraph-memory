import * as R from "remeda";
import { binarizeHypergraph, computeConfusionDensity } from "./compiler.js";
import { createTextRanker, stripAffixes, type TextRanker } from "./similarity.js";
import {
  resolveConfig,
  type BoundaryCase,
  type EntityNodeAttr,
  type HarnessConfig,
  type HyperEdgeNodeAttr,
  type LeviGraph,
  type RetrievalMode,
  type RetrievalResult,
  type RetrievalScorer,
  type ScoredId,
} from "./types.js";

export interface RetrievalIndex {
  specHash: string;
  exemplars: TextRanker;
  cues: TextRanker;
  labels: TextRanker;
  lessonIds: string[];
}

export function createRetrievalIndex(
  graph: LeviGraph,
  scorer: RetrievalScorer = "idf-jaccard",
): RetrievalIndex {
  const exDocs: Array<{ id: string; text: string }> = [];
  const cueDocs: Array<{ id: string; text: string }> = [];
  const labelDocs: Array<{ id: string; text: string }> = [];
  const lessonIds: string[] = [];

  graph.forEachNode((id, attr) => {
    if (attr.kind !== "entity") return;
    if (attr.nodeType === "example") exDocs.push({ id, text: attr.text });
    else if (attr.nodeType === "concept") cueDocs.push({ id, text: attr.text });
    else if (attr.nodeType === "lesson") lessonIds.push(id);
    else if (attr.nodeType === "label") {
      // Label playbook ranking uses label name + attached cues (Appendix C.4)
      const cues = graph
        .neighbors(id)
        .filter(
          (hid) =>
            (graph.getNodeAttributes(hid) as HyperEdgeNodeAttr).edgeType === "supports_label",
        )
        .flatMap((hid) => graph.neighbors(hid))
        .map((nid) => graph.getNodeAttributes(nid))
        .filter((a): a is EntityNodeAttr => a.kind === "entity" && a.nodeType === "concept")
        .map((a) => a.text);
      labelDocs.push({ id, text: [attr.text, ...cues].join(" ") });
    }
  });

  return {
    specHash: graph.getAttribute("specHash"),
    exemplars: createTextRanker(exDocs, scorer),
    cues: createTextRanker(cueDocs, scorer),
    labels: createTextRanker(labelDocs, scorer),
    lessonIds,
  };
}

const incidentLabelsOf = (graph: LeviGraph, entityId: string): string[] =>
  R.unique(
    graph
      .neighbors(entityId)
      .filter(
        (hid) => (graph.getNodeAttributes(hid) as HyperEdgeNodeAttr).edgeType === "supports_label",
      )
      .flatMap((hid) => graph.neighbors(hid))
      .filter((nid) => {
        const a = graph.getNodeAttributes(nid);
        return a.kind === "entity" && a.nodeType === "label";
      }),
  );

const incidentExamplesOf = (graph: LeviGraph, labelId: string): string[] =>
  R.unique(
    graph
      .neighbors(labelId)
      .filter(
        (hid) => (graph.getNodeAttributes(hid) as HyperEdgeNodeAttr).edgeType === "supports_label",
      )
      .flatMap((hid) => graph.neighbors(hid))
      .filter((nid) => {
        const a = graph.getNodeAttributes(nid);
        return a.kind === "entity" && a.nodeType === "example";
      }),
  );

function scoreHyperedge(
  graph: LeviGraph,
  hid: string,
  activation: Map<string, number>,
  halfLife: number,
): { edgeScore: number; meanAct: number } {
  const attr = graph.getNodeAttributes(hid) as HyperEdgeNodeAttr;
  const members = graph.neighbors(hid);
  const meanAct = members.length
    ? R.sumBy(members, (m) => activation.get(m) ?? 0) / members.length
    : 0;
  const edgeScore =
    meanAct *
    attr.confidence *
    (1 + Math.log(1 + attr.frequency)) *
    Math.pow(2, -(attr.age / Math.max(1e-6, halfLife)));
  return { edgeScore, meanAct };
}

export function retrieveSubgraph(
  inputGraph: LeviGraph,
  query: string,
  opts?: {
    mode?: RetrievalMode;
    scorer?: RetrievalScorer;
    config?: Partial<HarnessConfig>;
    index?: RetrievalIndex;
  },
): RetrievalResult {
  const cfg = resolveConfig(opts?.config);
  const mode = opts?.mode ?? "hypergraph";
  const graph = mode === "binarized" ? binarizeHypergraph(inputGraph) : inputGraph;
  const index =
    opts?.index && mode !== "binarized" && opts.index.specHash === graph.getAttribute("specHash")
      ? opts.index
      : createRetrievalIndex(graph, opts?.scorer);

  const { sharedPrefix, sharedSuffix } = graph.getAttributes();
  const strippedQuery = stripAffixes(query, sharedPrefix, sharedSuffix);
  const rankedEx = index.exemplars.rankAll(strippedQuery);
  const exScores = new Map(rankedEx.map((r) => [r.id, r.score]));

  // Select up to 2 exemplars/label across top 14 labels, max 22 overall (Table C.4)
  const leadingLabels: string[] = [];
  const allowedLabels = new Set<string>();
  for (const item of rankedEx) {
    for (const lid of incidentLabelsOf(graph, item.id)) {
      if (!allowedLabels.has(lid) && allowedLabels.size < cfg.maxLabelsCovered) {
        allowedLabels.add(lid);
        leadingLabels.push(lid);
      }
    }
    if (allowedLabels.size >= cfg.maxLabelsCovered) break;
  }

  const labelCounts = new Map<string, number>();
  const selectedExemplars: ScoredId[] = [];
  for (const item of rankedEx) {
    if (selectedExemplars.length >= cfg.maxExemplarsTotal) break;
    const eligible = incidentLabelsOf(graph, item.id).filter(
      (lid) => allowedLabels.has(lid) && (labelCounts.get(lid) ?? 0) < cfg.maxExemplarsPerLabel,
    );
    if (!eligible.length) continue;
    selectedExemplars.push(item);
    for (const lid of eligible) labelCounts.set(lid, (labelCounts.get(lid) ?? 0) + 1);
  }

  // Boundary cases D gated on >= 0.5 confusion_cluster density
  const confusionDensity = computeConfusionDensity(inputGraph);
  const boundaryCases: BoundaryCase[] = [];
  if (mode !== "flat" && confusionDensity >= cfg.confusionDensityThreshold) {
    const seenAlts = new Set<string>();
    for (const leaderId of leadingLabels.slice(0, cfg.candidateLabelsExpanded)) {
      const clusters = R.sortBy(
        graph
          .neighbors(leaderId)
          .filter(
            (hid) =>
              (graph.getNodeAttributes(hid) as HyperEdgeNodeAttr).edgeType === "confusion_cluster",
          ),
        [(hid) => (graph.getNodeAttributes(hid) as HyperEdgeNodeAttr).confidence, "desc"],
        [(hid) => hid, "asc"],
      );
      for (const hid of clusters) {
        if (boundaryCases.length >= cfg.maxBoundaryCases) break;
        const members = graph.neighbors(hid);
        const altId = members.find(
          (m) =>
            m !== leaderId && (graph.getNodeAttributes(m) as EntityNodeAttr).nodeType === "label",
        );
        if (!altId || seenAlts.has(altId)) continue;

        const directRule = members.find(
          (m) => (graph.getNodeAttributes(m) as EntityNodeAttr).nodeType === "error_pattern",
        );
        const bestEx = R.pipe(
          incidentExamplesOf(graph, altId),
          R.sortBy([(eid) => exScores.get(eid) ?? 0, "desc"]),
          R.first(),
        );
        seenAlts.add(altId);
        boundaryCases.push({
          sourceLabel: (graph.getNodeAttributes(leaderId) as EntityNodeAttr).text,
          alternativeLabel: (graph.getNodeAttributes(altId) as EntityNodeAttr).text,
          ruleText: directRule ? (graph.getNodeAttributes(directRule) as EntityNodeAttr).text : "",
          exemplarId: bestEx ?? null,
          confidence: (graph.getNodeAttributes(hid) as HyperEdgeNodeAttr).confidence,
        });
      }
    }
  }

  const rawLabelRanking = index.labels.rankAll(strippedQuery);
  if (!boundaryCases.length || mode === "flat") {
    return {
      strippedQuery,
      mode,
      traversalUsed: false,
      confusionDensity,
      selectedExemplars,
      traversedExemplars: [],
      boundaryCases: [],
      rankedLabelIds: rawLabelRanking,
      traversedHyperedgeIds: [],
      lessonIds: index.lessonIds.slice(0, cfg.maxGlobalRulesRendered),
    };
  }

  // Breadth-first hypergraph expansion with per-hop edge budget ceil(B_E * (j + 1) / H)
  const activation = new Map<string, number>();
  for (const e of rankedEx.slice(0, cfg.exemplarSeeds))
    if (e.score > 0) activation.set(e.id, e.score);
  for (const c of index.cues.rankAll(strippedQuery).slice(0, cfg.cueSeeds)) {
    if (c.score > 0) activation.set(c.id, Math.max(activation.get(c.id) ?? 0, c.score));
  }

  const visitedHedges = new Set<string>();
  const traversedHyperedgeIds: string[] = [];
  let frontier = new Set<string>(activation.keys());

  for (let hop = 0; hop < cfg.maxHops; hop++) {
    const remaining =
      Math.ceil((cfg.hyperedgeBudget * (hop + 1)) / cfg.maxHops) - traversedHyperedgeIds.length;
    if (remaining <= 0 || !frontier.size) break;

    const candidates = R.pipe(
      Array.from(frontier),
      R.flatMap((nid) => graph.neighbors(nid)),
      R.unique(),
      R.filter((hid) => !visitedHedges.has(hid)),
      R.map((hid) => ({ hid, ...scoreHyperedge(graph, hid, activation, cfg.recencyHalfLife) })),
      R.filter((x) => x.edgeScore > 0),
      R.sortBy([(x) => x.edgeScore, "desc"], [(x) => x.hid, "asc"]),
      R.take(remaining),
    );

    const nextFrontier = new Set<string>();
    for (const c of candidates) {
      visitedHedges.add(c.hid);
      traversedHyperedgeIds.push(c.hid);
      for (const nid of graph.neighbors(c.hid)) {
        if (!activation.has(nid)) {
          activation.set(nid, c.meanAct);
          nextFrontier.add(nid);
        }
      }
    }
    frontier = nextFrontier;
  }

  const traversedEntities = R.unique(traversedHyperedgeIds.flatMap((hid) => graph.neighbors(hid)));
  const traversedExemplars: ScoredId[] = R.pipe(
    traversedEntities,
    R.filter((id) => (graph.getNodeAttributes(id) as EntityNodeAttr).nodeType === "example"),
    R.map((id) => ({ id, score: exScores.get(id) ?? activation.get(id) ?? 0 })),
    R.sortBy([(x) => x.score, "desc"], [(x) => x.id, "asc"]),
  );

  const labelBoost = new Map(
    traversedEntities
      .filter((id) => (graph.getNodeAttributes(id) as EntityNodeAttr).nodeType === "label")
      .map((id) => [id, activation.get(id) ?? 0]),
  );

  const rankedLabelIds = R.sortBy(
    rawLabelRanking.map((r) => ({ id: r.id, score: r.score + (labelBoost.get(r.id) ?? 0) })),
    [(x) => x.score, "desc"],
    [(x) => x.id, "asc"],
  );

  return {
    strippedQuery,
    mode,
    traversalUsed: true,
    confusionDensity,
    selectedExemplars,
    traversedExemplars,
    boundaryCases,
    rankedLabelIds,
    traversedHyperedgeIds,
    lessonIds: index.lessonIds.slice(0, cfg.maxGlobalRulesRendered),
  };
}
