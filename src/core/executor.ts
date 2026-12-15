import { canonicalizeLabel, normText } from "./normalize.js";
import type { HyperGraph } from "./types.js";

export interface ExecutorPromptOptions {
  multiLabel?: boolean;
}

/**
 * Frozen-executor scaffold (Listing D.1 shape): rendered memory, then the problem,
 * then a strict JSON answer contract. `**Problem:**` carries the ORIGINAL query
 * (shared affixes intact); the memory shows affix-stripped cases.
 */
export function buildExecutorPrompt(
  graph: HyperGraph,
  context: string,
  query: string,
  opts: ExecutorPromptOptions = {},
): string {
  const labels = Object.values(graph.nodes)
    .filter((n) => n.type === "label")
    .map((n) => n.text);
  const answer = opts.multiLabel
    ? '"final_answer" is a JSON array of every applicable label'
    : '"final_answer" is exactly one label';
  return [
    "Classify the problem using only the labels below.",
    `Labels: ${labels.join(" | ")}`,
    context,
    `**Problem:** ${query}`,
    `Respond with ONLY a JSON object: {"reasoning": "...", "final_answer": ...} where ${answer} copied verbatim from the label list.`,
  ]
    .filter(Boolean)
    .join("\n\n");
}

/** First balanced top-level {...} in `raw`, tolerant of code fences and prose. */
export function extractJsonObject(raw: string): unknown {
  const text = raw.replace(/```(?:json)?/gi, "");
  for (let start = text.indexOf("{"); start !== -1; start = text.indexOf("{", start + 1)) {
    let depth = 0;
    let inStr = false;
    for (let i = start; i < text.length; i++) {
      const c = text[i]!;
      if (inStr) {
        if (c === "\\") i++;
        else if (c === '"') inStr = false;
      } else if (c === '"') inStr = true;
      else if (c === "{") depth++;
      else if (c === "}" && --depth === 0) {
        try {
          return JSON.parse(text.slice(start, i + 1));
        } catch {
          break;
        }
      }
    }
  }
  return undefined;
}

export interface ParsedAnswer {
  reasoning: string;
  labels: string[];
  parsed: boolean;
}

/** Parse the executor's JSON reply; labels are canonicalized against the closed inventory. */
export function parseExecutorOutput(raw: string, closed: readonly string[]): ParsedAnswer {
  const obj = extractJsonObject(raw);
  if (!obj || typeof obj !== "object") return { reasoning: "", labels: [], parsed: false };
  const o = obj as Record<string, unknown>;
  const reasoning = typeof o.reasoning === "string" ? o.reasoning : "";
  const fa = o.final_answer;
  const candidates = Array.isArray(fa) ? fa : typeof fa === "string" ? [fa] : [];
  const labels: string[] = [];
  const push = (s: unknown) => {
    const l = typeof s === "string" ? canonicalizeLabel(s, closed) : null;
    if (l && !labels.includes(l)) labels.push(l);
  };
  for (const c of candidates) {
    if (typeof c !== "string") continue;
    const exact = closed.some((l) => normText(l) === normText(c));
    // "a, b" style multi-label answers split before fuzzy containment can swallow them
    if (!exact && /[;,]/.test(c)) c.split(/[;,]/).forEach(push);
    else push(c);
  }
  return { reasoning, labels, parsed: labels.length > 0 };
}

/** Set-F1 between predicted and gold labels; reduces to exact match for one label each. */
export function scoreAnswer(predicted: readonly string[], gold: readonly string[]): number {
  const p = new Set(predicted);
  const g = new Set(gold);
  const hit = [...p].filter((x) => g.has(x)).length;
  if (hit === 0) return 0;
  const precision = hit / p.size;
  const recall = hit / g.size;
  return (2 * precision * recall) / (precision + recall);
}
