/**
 * File-path wrappers over the pure kernel. Still Pi-agnostic: node:fs only.
 */
import { mkdir, readFile, stat, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { compileSpec, deserializeHypergraph, serializeHypergraph } from "./compiler.js";
import { renderSubgraph } from "./renderer.js";
import { createRetrievalIndex, retrieveSubgraph, type RetrievalIndex } from "./retriever.js";
import type {
  LabeledRecord,
  LeviGraph,
  RenderedContext,
  RetrievalMode,
  RetrievalScorer,
  SerializedHyperGraph,
} from "./types.js";

/** Read train/val JSONL: `{"index"?, "text", "label"}` per line; missing index = zero-based line order. */
export async function readJsonl(path: string): Promise<LabeledRecord[]> {
  const out: LabeledRecord[] = [];
  const lines = (await readFile(path, "utf8")).split(/\r?\n/).filter((l) => l.trim());
  for (const [i, line] of lines.entries()) {
    let o: Record<string, unknown>;
    try {
      o = JSON.parse(line) as Record<string, unknown>;
    } catch {
      throw new Error(`${path}: line ${i + 1} is not valid JSON`);
    }
    const label = o.label;
    const ok =
      typeof label === "string" ||
      (Array.isArray(label) && label.every((x) => typeof x === "string"));
    if (typeof o.text !== "string" || !ok)
      throw new Error(`${path}: line ${i + 1} needs string "text" and string|string[] "label"`);
    out.push({
      index: typeof o.index === "number" ? o.index : i,
      text: o.text,
      label: label as string | string[],
    });
  }
  return out;
}

/** Parse labels.txt: one label per line; blank lines and `#` comments ignored. */
export function parseLabelsText(text: string): string[] {
  const out: string[] = [];
  for (const line of text.split(/\r?\n/)) {
    const t = line.trim();
    if (t && !t.startsWith("#") && !out.includes(t)) out.push(t);
  }
  return out;
}

export async function readLabels(path: string): Promise<string[]> {
  return parseLabelsText(await readFile(path, "utf8"));
}

export async function writeJson(path: string, value: unknown): Promise<void> {
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, JSON.stringify(value, null, 2) + "\n");
}

export interface CompileParams {
  specPath: string;
  trainPath: string;
  outPath: string;
  closedLabelsPath?: string | undefined;
}

export interface CompileReport {
  outPath: string;
  specHash: string;
  nodes: number;
  hyperedges: number;
  labels: number;
  concepts: number;
  examples: number;
  confusionClusters: number;
  sharedPrefixChars: number;
  sharedSuffixChars: number;
}

export function summarizeGraph(graph: LeviGraph): Omit<CompileReport, "outPath"> {
  const r = { nodes: 0, hyperedges: 0, labels: 0, concepts: 0, examples: 0, confusionClusters: 0 };
  graph.forEachNode((_id, a) => {
    r.nodes++;
    if (a.kind === "hyperedge") {
      r.hyperedges++;
      if (a.edgeType === "confusion_cluster") r.confusionClusters++;
    } else if (a.nodeType === "label") r.labels++;
    else if (a.nodeType === "concept") r.concepts++;
    else if (a.nodeType === "example") r.examples++;
  });
  const { specHash, sharedPrefix, sharedSuffix } = graph.getAttributes();
  return {
    ...r,
    specHash,
    sharedPrefixChars: sharedPrefix.length,
    sharedSuffixChars: sharedSuffix.length,
  };
}

/** kg_spec.json + train.jsonl (+ labels.txt) -> graph.json (graphology export). */
export async function compileSpecFile(p: CompileParams): Promise<CompileReport> {
  const [rawText, train, closed] = await Promise.all([
    readFile(p.specPath, "utf8"),
    readJsonl(p.trainPath),
    p.closedLabelsPath ? readLabels(p.closedLabelsPath) : Promise.resolve(undefined),
  ]);
  const graph = compileSpec(JSON.parse(rawText), train, { closedLabels: closed });
  await writeJson(p.outPath, serializeHypergraph(graph));
  return { outPath: p.outPath, ...summarizeGraph(graph) };
}

export interface FrozenMemory {
  graph: LeviGraph;
  index: RetrievalIndex;
}

const frozenCache = new Map<
  string,
  { mtimeMs: number; scorer: RetrievalScorer; memory: FrozenMemory }
>();

/** Load a compiled graph and its retrieval index; cached per path+mtime so frozen memory is built once per session. */
export async function loadFrozen(
  path: string,
  scorer: RetrievalScorer = "idf-jaccard",
): Promise<FrozenMemory> {
  const { mtimeMs } = await stat(path);
  const hit = frozenCache.get(path);
  if (hit && hit.mtimeMs === mtimeMs && hit.scorer === scorer) return hit.memory;
  const graph = deserializeHypergraph(
    JSON.parse(await readFile(path, "utf8")) as SerializedHyperGraph,
  );
  const memory = { graph, index: createRetrievalIndex(graph, scorer) };
  frozenCache.set(path, { mtimeMs, scorer, memory });
  return memory;
}

/** Retrieve + render against a frozen graph file. */
export async function renderFrozen(
  graphPath: string,
  query: string,
  mode: RetrievalMode = "hypergraph",
): Promise<RenderedContext & { traversedHyperedges: number }> {
  const { graph, index } = await loadFrozen(graphPath);
  const retrieval = retrieveSubgraph(graph, query, { mode, index });
  return {
    ...renderSubgraph(graph, retrieval),
    traversedHyperedges: retrieval.traversedHyperedgeIds.length,
  };
}
