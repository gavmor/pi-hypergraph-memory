/**
 * File-path wrappers over the pure kernel. Still Pi-agnostic: node:fs only.
 */
import { mkdir, readFile, stat, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { compileRaw, type CompileStats } from "./compiler.js";
import { parseLabelsText } from "./normalize.js";
import { render } from "./renderer.js";
import { retrieve } from "./retriever.js";
import type { HyperGraph, Rendered, Retrieval, RetrievalMode, TrainingRecord } from "./types.js";

/** Read train/val JSONL: `{"index"?, "text", "label"}` per line; missing index = zero-based line order. */
export async function readJsonl(path: string): Promise<TrainingRecord[]> {
  const out: TrainingRecord[] = [];
  const lines = (await readFile(path, "utf8")).split(/\r?\n/).filter((l) => l.trim());
  for (const [i, line] of lines.entries()) {
    let o: Record<string, unknown>;
    try {
      o = JSON.parse(line) as Record<string, unknown>;
    } catch {
      throw new Error(`${path}: line ${i + 1} is not valid JSON`);
    }
    const label = o.label;
    const ok = typeof label === "string" || (Array.isArray(label) && label.every((x) => typeof x === "string"));
    if (typeof o.text !== "string" || !ok) throw new Error(`${path}: line ${i + 1} needs string "text" and string|string[] "label"`);
    out.push({ index: typeof o.index === "number" ? o.index : i, text: o.text, label: label as string | string[] });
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

export interface CompileReport extends CompileStats {
  outPath: string;
  warnings: string[];
}

/** kg_spec.json + train.jsonl (+ labels.txt) -> graph.json. */
export async function compileSpec(p: CompileParams): Promise<CompileReport> {
  const [rawText, train, closed] = await Promise.all([
    readFile(p.specPath, "utf8"),
    readJsonl(p.trainPath),
    p.closedLabelsPath ? readLabels(p.closedLabelsPath) : Promise.resolve([]),
  ]);
  const { graph, stats, warnings } = compileRaw(JSON.parse(rawText), train, { closedLabels: closed });
  await writeJson(p.outPath, graph);
  return { ...stats, outPath: p.outPath, warnings };
}

const graphCache = new Map<string, { mtimeMs: number; graph: HyperGraph }>();

/** Load a compiled graph; cached per path+mtime so frozen memory is parsed once per session. */
export async function loadGraph(path: string): Promise<HyperGraph> {
  const { mtimeMs } = await stat(path);
  const hit = graphCache.get(path);
  if (hit && hit.mtimeMs === mtimeMs) return hit.graph;
  const graph = JSON.parse(await readFile(path, "utf8")) as HyperGraph;
  graphCache.set(path, { mtimeMs, graph });
  return graph;
}

export async function retrieveAndRender(
  graphPath: string,
  query: string,
  mode: RetrievalMode = "hypergraph",
): Promise<Rendered & { trace: Retrieval["trace"] }> {
  const r = retrieve(await loadGraph(graphPath), query, { mode });
  return { ...render(r), trace: r.trace };
}
