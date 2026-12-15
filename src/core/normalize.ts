import { createHash } from "node:crypto";
import { canonicalize } from "json-canonicalize";
import * as R from "remeda";
import { z } from "zod";
import {
  resolveConfig,
  type DistinguishRule,
  type HarnessConfig,
  type KgSpec,
  type LabelSpecBlock,
  type LabelValue,
  type SpecStats,
} from "./types.js";

export const normalizeText = (s: string): string => s.trim().replace(/\s+/g, " ");

export const truncateText = (s: string, max: number): string => {
  const clean = normalizeText(s);
  return clean.length <= max ? clean : clean.slice(0, max).trimEnd();
};

export const normalizeLabelValue = (label: LabelValue): string[] =>
  R.unique((Array.isArray(label) ? label : [label]).map(normalizeText).filter(Boolean));

/**
 * Closed-label canonicalization (Appendix C.2): exact case-insensitive match, then containment
 * in either direction, then drop. Containment must be unambiguous (exactly one closed label
 * matches) and the name must be long enough to be meaningful (3 chars, or 2 for CJK), so a
 * stray "a" cannot silently map onto some label.
 */
export function canonicalizeLabel(raw: string, closedLabels?: readonly string[]): string | null {
  const clean = normalizeText(raw);
  if (!clean) return null;
  if (!closedLabels?.length) return clean;

  const lower = clean.toLowerCase();
  const normalized = closedLabels.map(normalizeText);
  const exact = normalized.find((c) => c.toLowerCase() === lower);
  if (exact) return exact;

  const minContainmentLen = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/u.test(clean)
    ? 2
    : 3;
  if (clean.length < minContainmentLen) return null;

  const matches = normalized.filter(
    (c) => c.toLowerCase().includes(lower) || lower.includes(c.toLowerCase()),
  );
  return matches.length === 1 ? matches[0]! : null;
}

const RawDistinguishSchema = z.union([
  z.tuple([z.string(), z.string()]).transform(([against, rule]) => ({ against, rule })),
  z
    .object({
      against: z.string().optional(),
      label: z.string().optional(),
      confusable: z.string().optional(),
      rule: z.string().optional(),
      difference: z.string().optional(),
      text: z.string().optional(),
    })
    .transform((o) => ({
      against: o.against ?? o.label ?? o.confusable ?? "",
      rule: o.rule ?? o.difference ?? o.text ?? "",
    })),
]);

const RawBlockSchema = z.object({
  cues: z.array(z.unknown()).catch([]),
  distinguish: z.array(z.unknown()).catch([]),
});

const RawSpecSchema = z.object({
  labels: z
    .union([
      z.array(z.record(z.unknown())).transform((arr) =>
        arr.flatMap((e) => {
          const name =
            typeof e.label === "string" ? e.label : typeof e.name === "string" ? e.name : null;
          return name ? ([[name, e]] as const) : [];
        }),
      ),
      z.record(z.unknown()).transform((rec) => Object.entries(rec)),
    ])
    .catch([]),
  exemplars: z.array(z.unknown()).catch([]),
  rules: z.array(z.unknown()).catch([]),
});

export function normalizeSpec(
  raw: unknown,
  opts?: { closedLabels?: readonly string[]; config?: Partial<HarnessConfig> },
): KgSpec {
  const cfg = resolveConfig(opts?.config);
  const parsed = RawSpecSchema.catch({ labels: [], exemplars: [], rules: [] }).parse(raw);

  const labelPairs = R.pipe(
    parsed.labels,
    R.map(([rawName, rawBlock]) => {
      const name = canonicalizeLabel(rawName, opts?.closedLabels);
      if (!name) return null;
      const block = RawBlockSchema.catch({ cues: [], distinguish: [] }).parse(rawBlock);

      const cues = R.pipe(
        block.cues,
        R.filter((c): c is string => typeof c === "string"),
        R.map((c) => truncateText(c, cfg.maxCueChars)),
        R.filter(Boolean),
        R.uniqueBy((c) => c.toLowerCase()),
        R.take(cfg.maxCuesPerLabel),
      );

      const distinguish: DistinguishRule[] = R.pipe(
        block.distinguish,
        R.map((d) => RawDistinguishSchema.safeParse(d)),
        R.filter((r) => r.success),
        R.map((r) => {
          const against = canonicalizeLabel(r.data.against, opts?.closedLabels);
          const rule = truncateText(r.data.rule, cfg.maxDistinguishChars);
          return against && against !== name && rule ? { against, rule } : null;
        }),
        R.filter(R.isNonNullish),
        R.uniqueBy((d) => `${d.against.toLowerCase()}::${d.rule.toLowerCase()}`),
        R.take(cfg.maxDistinguishPerLabel),
      );

      return [name, { cues, distinguish }] as [string, LabelSpecBlock];
    }),
    R.filter(R.isNonNullish),
    R.uniqueBy(([name]) => name),
    R.sortBy(([name]) => name),
  );

  const exemplars = R.pipe(
    parsed.exemplars,
    // z.coerce.number() would turn null/""/true into 0/0/1, so admit only numbers and numeric strings.
    R.filter((v) => typeof v === "number" || (typeof v === "string" && v.trim() !== "")),
    R.map((v) => z.coerce.number().int().nonnegative().safeParse(v)),
    R.filter((r) => r.success),
    R.map((r) => r.data),
    R.unique(),
    R.sortBy((n) => n),
  );

  const rules = R.pipe(
    parsed.rules,
    R.filter((r): r is string => typeof r === "string"),
    R.map((r) => truncateText(r, cfg.maxGlobalRuleChars)),
    R.filter(Boolean),
    R.uniqueBy((r) => r.toLowerCase()),
    R.take(cfg.maxGlobalRules),
  );

  return { labels: Object.fromEntries(labelPairs), exemplars, rules };
}

export const describeSpec = (spec: KgSpec): SpecStats => ({
  labels: Object.keys(spec.labels).length,
  cues: R.sumBy(Object.values(spec.labels), (b) => b.cues.length),
  distinguish: R.sumBy(Object.values(spec.labels), (b) => b.distinguish.length),
  exemplars: spec.exemplars.length,
  rules: spec.rules.length,
});

/** Entry counts of builder output as parsed leniently, before any filtering, capping, or dedupe. */
export function describeRawSpec(raw: unknown): SpecStats {
  const parsed = RawSpecSchema.catch({ labels: [], exemplars: [], rules: [] }).parse(raw);
  const blocks = parsed.labels.map(([, b]) =>
    RawBlockSchema.catch({ cues: [], distinguish: [] }).parse(b),
  );
  return {
    labels: parsed.labels.length,
    cues: R.sumBy(blocks, (b) => b.cues.length),
    distinguish: R.sumBy(blocks, (b) => b.distinguish.length),
    exemplars: parsed.exemplars.length,
    rules: parsed.rules.length,
  };
}

export const hashSpec = (spec: KgSpec): string =>
  createHash("sha256").update(canonicalize(spec)).digest("hex");
