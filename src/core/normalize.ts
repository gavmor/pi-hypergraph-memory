import { createHash } from "node:crypto";
import { DEFAULTS, type Config, type KgSpec, type TrainingRecord } from "./types.js";

export function normText(s: string): string {
  return s.normalize("NFKC").toLowerCase().replace(/\s+/g, " ").trim();
}

function stableStringify(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(stableStringify).join(",")}]`;
  if (v && typeof v === "object") {
    const o = v as Record<string, unknown>;
    return `{${Object.keys(o)
      .sort()
      .map((k) => `${JSON.stringify(k)}:${stableStringify(o[k])}`)
      .join(",")}}`;
  }
  return JSON.stringify(v) ?? "null";
}

/** Key-order-independent content hash (sha256, hex prefix). */
export function contentHash(v: unknown, len = 16): string {
  return createHash("sha256").update(stableStringify(v)).digest("hex").slice(0, len);
}

function clip(s: string, max: number): string {
  const t = s.replace(/\s+/g, " ").trim();
  return t.length <= max ? t : t.slice(0, max).trimEnd();
}

/**
 * Canonicalize a builder-supplied label against a closed inventory:
 * case-insensitive exact match, then containment (inventory label inside the
 * name — unique longest wins; or the name inside exactly one inventory label).
 * Returns null when nothing matches unambiguously.
 */
export function canonicalizeLabel(name: string, closed: readonly string[]): string | null {
  const n = normText(name);
  if (!n) return null;
  const norm = closed.map((c) => [c, normText(c)] as const);
  const exact = norm.find(([, cn]) => cn === n);
  if (exact) return exact[0];

  const inside = norm.filter(([, cn]) => cn && n.includes(cn));
  if (inside.length) {
    const longest = Math.max(...inside.map(([, cn]) => cn.length));
    const top = inside.filter(([, cn]) => cn.length === longest);
    return top.length === 1 ? top[0]![0] : null;
  }
  const contains = norm.filter(([, cn]) => cn.includes(n));
  return contains.length === 1 ? contains[0]![0] : null;
}

export interface NormalizeContext {
  /** Closed label inventory. Names that do not canonicalize are dropped. */
  closedLabels: readonly string[];
  /** Valid exemplar indices (TrainingRecord.index values). */
  trainIndices: ReadonlySet<number>;
  cfg?: Config;
}

export interface NormalizeResult {
  spec: KgSpec;
  warnings: string[];
}

const asArray = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
const asString = (v: unknown): string => (typeof v === "string" ? v : "");

/** Coerce arbitrary builder JSON into a capped, closed-label KgSpec (Table C.2). */
export function normalizeSpec(raw: unknown, ctx: NormalizeContext): NormalizeResult {
  const cfg = ctx.cfg ?? DEFAULTS;
  const warnings: string[] = [];
  const spec: KgSpec = { labels: {}, exemplars: [], rules: [] };
  const r = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;

  const rawLabels = (r.labels && typeof r.labels === "object" ? r.labels : {}) as Record<string, unknown>;
  for (const [name, blockRaw] of Object.entries(rawLabels)) {
    const label = canonicalizeLabel(name, ctx.closedLabels);
    if (!label) {
      warnings.push(`dropped unknown label "${name}"`);
      continue;
    }
    const block = (blockRaw && typeof blockRaw === "object" ? blockRaw : {}) as Record<string, unknown>;
    const out = (spec.labels[label] ??= { cues: [], distinguish: [] });

    const seenCues = new Set(out.cues.map(normText));
    for (const c of asArray(block.cues)) {
      const cue = clip(asString(c), cfg.maxCueChars);
      if (!cue || seenCues.has(normText(cue))) continue;
      seenCues.add(normText(cue));
      out.cues.push(cue);
    }
    for (const d of asArray(block.distinguish)) {
      const dd = (d && typeof d === "object" ? d : {}) as Record<string, unknown>;
      const against = canonicalizeLabel(asString(dd.against), ctx.closedLabels);
      const rule = clip(asString(dd.rule), cfg.maxDistinguishChars);
      if (!against || against === label || !rule) {
        if (asString(dd.against)) warnings.push(`dropped distinguish ${label} vs "${asString(dd.against)}"`);
        continue;
      }
      if (out.distinguish.some((x) => x.against === against && normText(x.rule) === normText(rule))) continue;
      out.distinguish.push({ against, rule });
    }
  }
  for (const [label, block] of Object.entries(spec.labels)) {
    if (block.cues.length > cfg.maxCuesPerLabel) {
      warnings.push(`${label}: cues capped at ${cfg.maxCuesPerLabel}`);
      block.cues.length = cfg.maxCuesPerLabel;
    }
    if (block.distinguish.length > cfg.maxDistinguishPerLabel) {
      warnings.push(`${label}: distinguish capped at ${cfg.maxDistinguishPerLabel}`);
      block.distinguish.length = cfg.maxDistinguishPerLabel;
    }
  }

  const seenEx = new Set<number>();
  for (const e of asArray(r.exemplars)) {
    const n = typeof e === "number" ? e : typeof e === "string" && e.trim() !== "" ? Number(e) : NaN;
    if (!Number.isInteger(n) || !ctx.trainIndices.has(n)) {
      warnings.push(`dropped exemplar ${String(e)}: not in train`);
      continue;
    }
    if (!seenEx.has(n)) {
      seenEx.add(n);
      spec.exemplars.push(n);
    }
  }

  const seenRules = new Set<string>();
  for (const x of asArray(r.rules)) {
    const rule = clip(asString(x), cfg.maxGlobalRuleChars);
    if (!rule || seenRules.has(normText(rule))) continue;
    seenRules.add(normText(rule));
    spec.rules.push(rule);
  }
  if (spec.rules.length > cfg.maxGlobalRules) {
    warnings.push(`rules capped at ${cfg.maxGlobalRules}`);
    spec.rules.length = cfg.maxGlobalRules;
  }
  return { spec, warnings };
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

export function labelsOfTrain(train: readonly TrainingRecord[]): string[] {
  const out = new Set<string>();
  for (const t of train) for (const l of Array.isArray(t.label) ? t.label : [t.label]) out.add(l);
  return [...out];
}
