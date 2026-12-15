import * as R from "remeda";
import { retrieveSubgraph, type RetrievalIndex } from "./retriever.js";
import {
  resolveConfig,
  type EntityNodeAttr,
  type HarnessConfig,
  type HyperEdgeNodeAttr,
  type LeviGraph,
  type RenderedContext,
  type RetrievalMode,
  type RetrievalResult,
  type RetrievalScorer,
} from "./types.js";

function guidanceForLabel(
  graph: LeviGraph,
  labelId: string,
): {
  cues: string[];
  distinguish: Array<{ against: string; rule: string }>;
} {
  const cues: string[] = [];
  const distinguish: Array<{ against: string; rule: string }> = [];

  for (const hid of graph.neighbors(labelId)) {
    const hedge = graph.getNodeAttributes(hid) as HyperEdgeNodeAttr;
    const members = graph.neighbors(hid);
    if (hedge.edgeType === "supports_label") {
      for (const m of members) {
        const a = graph.getNodeAttributes(m) as EntityNodeAttr;
        if (a.nodeType === "concept") cues.push(a.text);
      }
    } else if (hedge.edgeType === "confusion_cluster") {
      const other = members.find(
        (m) => m !== labelId && (graph.getNodeAttributes(m) as EntityNodeAttr).nodeType === "label",
      );
      const err = members.find(
        (m) => (graph.getNodeAttributes(m) as EntityNodeAttr).nodeType === "error_pattern",
      );
      if (other && err) {
        distinguish.push({
          against: (graph.getNodeAttributes(other) as EntityNodeAttr).text,
          rule: (graph.getNodeAttributes(err) as EntityNodeAttr).text,
        });
      }
    }
  }

  return {
    cues: R.unique(cues),
    distinguish: R.uniqueBy(distinguish, (d) => `${d.against}::${d.rule}`),
  };
}

export function renderSubgraph(
  graph: LeviGraph,
  retrieval: RetrievalResult,
  opts?: {
    config?: Partial<HarnessConfig>;
    goldLabels?: readonly string[];
    labelFieldName?: string;
  },
): RenderedContext {
  const cfg = resolveConfig(opts?.config);
  const labelField = opts?.labelFieldName ?? "Diagnosis";
  const sections: string[] = [];
  let usedChars = 0;

  const appendSection = <T>(
    header: string,
    items: readonly T[],
    format: (item: T) => string,
    optsSec?: { cap?: number; sep?: string },
  ): T[] => {
    if (!items.length) return [];
    const sep = optsSec?.sep ?? "\n";
    const outerSep = sections.length ? 2 : 0;
    const head = `${header}\n`;
    const limit =
      optsSec?.cap !== undefined
        ? Math.min(cfg.contextBudgetChars, usedChars + outerSep + optsSec.cap)
        : cfg.contextBudgetChars;
    let cur = usedChars + outerSep + head.length;
    if (cur > limit) return [];

    const admitted: T[] = [];
    const blocks: string[] = [];
    for (const item of items) {
      const text = format(item);
      const add = text.length + (blocks.length ? sep.length : 0);
      if (cur + add > limit) continue; // Greedy whole-block admission, no truncation
      admitted.push(item);
      blocks.push(text);
      cur += add;
    }

    if (blocks.length) {
      const full = `${head}${blocks.join(sep)}`;
      sections.push(full);
      usedChars += outerSep + full.length;
    }
    return admitted;
  };

  // 1. Diagnostic guide playbook (4,500-char cap, 30 labels max)
  const playbookEntries = R.pipe(
    retrieval.rankedLabelIds,
    R.take(cfg.maxPlaybookLabels),
    R.map(({ id }) => {
      const label = (graph.getNodeAttributes(id) as EntityNodeAttr).text;
      const { cues, distinguish } = guidanceForLabel(graph, id);
      return cues.length || distinguish.length ? { label, cues, distinguish } : null;
    }),
    R.filter(R.isNonNullish),
  );

  const admittedPlaybook = appendSection(
    "Diagnostic guide (distilled from the training set):",
    playbookEntries,
    (e) =>
      [
        e.cues.length ? `- ${e.label}: ${e.cues.join("; ")}` : `- ${e.label}`,
        ...e.distinguish.map((d) => `  vs ${d.against}: ${d.rule}`),
      ].join("\n"),
    { cap: cfg.playbookBudgetChars },
  );
  const playbookCharCount = sections[0]?.length ?? 0;

  // 2. Global rules
  appendSection(
    "Key discriminative rules:",
    retrieval.lessonIds.slice(0, cfg.maxGlobalRulesRendered),
    (id) => `- ${(graph.getNodeAttributes(id) as EntityNodeAttr).text}`,
  );

  // 3. Exemplars (admit closest first under budget, render ascending so closest sits next to query)
  const reservedBoundary = new Set(
    retrieval.boundaryCases.map((b) => b.exemplarId).filter(R.isNonNullish),
  );
  const pool = R.pipe(
    [...retrieval.traversedExemplars, ...retrieval.selectedExemplars],
    R.filter((e) => !reservedBoundary.has(e.id)),
    R.uniqueBy((e) => e.id),
    R.sortBy([(e) => e.score, "desc"], [(e) => e.id, "asc"]),
  );

  const boundaryReserve = retrieval.boundaryCases.length
    ? Math.min(1_500, Math.floor(cfg.contextBudgetChars * 0.18))
    : 0;
  const exHeader = "Example cases from the training set:\n";
  const exLimit = Math.max(
    0,
    cfg.contextBudgetChars - usedChars - (sections.length ? 2 : 0) - boundaryReserve,
  );
  let exChars = exHeader.length;
  const chosenEx: typeof pool = [];

  for (const item of pool) {
    const a = graph.getNodeAttributes(item.id) as EntityNodeAttr;
    const blk = `Case: ${a.text}\n${labelField}: ${(a.labels ?? []).join(", ")}`;
    const add = blk.length + (chosenEx.length ? 2 : 0);
    if (exChars + add <= exLimit) {
      chosenEx.push(item);
      exChars += add;
    }
  }

  const ascendingEx = R.sortBy(chosenEx, [(e) => e.score, "asc"], [(e) => e.id, "asc"]);
  if (ascendingEx.length) {
    const full = `${exHeader}${ascendingEx
      .map((e) => {
        const a = graph.getNodeAttributes(e.id) as EntityNodeAttr;
        return `Case: ${a.text}\n${labelField}: ${(a.labels ?? []).join(", ")}`;
      })
      .join("\n\n")}`;
    sections.push(full);
    usedChars += (sections.length > 1 ? 2 : 0) + full.length;
  }

  // 4. Boundary look-alike cases
  const admittedBoundary = appendSection(
    "Boundary look-alike cases (different labels to distinguish):",
    retrieval.boundaryCases,
    (b) => {
      const exText = b.exemplarId
        ? (graph.getNodeAttributes(b.exemplarId) as EntityNodeAttr).text
        : null;
      return [
        `- Look-alike ${b.alternativeLabel} (vs ${b.sourceLabel}): ${b.ruleText}`,
        ...(exText ? [`  Case (${b.alternativeLabel}): ${exText}`] : []),
      ].join("\n");
    },
  );

  const renderedLabels = new Set(
    [
      ...admittedPlaybook.map((p) => p.label),
      ...ascendingEx.flatMap((e) => (graph.getNodeAttributes(e.id) as EntityNodeAttr).labels ?? []),
      ...admittedBoundary.map((b) => b.alternativeLabel),
    ].map((l) => l.toLowerCase()),
  );

  const context = sections.join("\n\n");
  return {
    context,
    charCount: context.length,
    playbookCharCount,
    admittedLabels: admittedPlaybook.map((p) => p.label),
    admittedExemplarIndices: ascendingEx
      .map((e) => (graph.getNodeAttributes(e.id) as EntityNodeAttr).trainIndex)
      .filter(R.isNonNullish),
    admittedBoundaryLabels: admittedBoundary.map((b) => b.alternativeLabel),
    traversalUsed: retrieval.traversalUsed,
    goldLabelInContext: (opts?.goldLabels ?? []).some((g) => renderedLabels.has(g.toLowerCase())),
  };
}

export const retrieveAndRender = (
  graph: LeviGraph,
  query: string,
  opts?: {
    mode?: RetrievalMode;
    scorer?: RetrievalScorer;
    config?: Partial<HarnessConfig>;
    index?: RetrievalIndex;
    goldLabels?: readonly string[];
    labelFieldName?: string;
  },
): RenderedContext => renderSubgraph(graph, retrieveSubgraph(graph, query, opts), opts);
