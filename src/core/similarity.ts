import { normText } from "./normalize.js";

/** Fixed English stopword list for the word view. */
export const STOPWORDS: ReadonlySet<string> = new Set(
  (
    "a about above after again against all am an and any are as at be because been before being below between both but by " +
    "can could did do does doing down during each few for from further had has have having he her here hers herself him " +
    "himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other " +
    "our ours ourselves out over own same she should so some such than that the their theirs them themselves then there " +
    "these they this those through to too under until up very was we were what when where which while who whom why will " +
    "with would you your yours yourself yourselves"
  ).split(" "),
);

/** Longest common literal prefix across all texts (empty for <2 texts). */
export function commonPrefix(texts: readonly string[]): string {
  if (texts.length < 2) return "";
  let p = texts[0]!;
  for (const t of texts) {
    let i = 0;
    const m = Math.min(p.length, t.length);
    while (i < m && p[i] === t[i]) i++;
    p = p.slice(0, i);
    if (!p) break;
  }
  return p;
}

/** Longest common literal suffix, not overlapping `reserved` leading chars of the shortest text. */
export function commonSuffix(texts: readonly string[], reserved = 0): string {
  if (texts.length < 2) return "";
  const room = Math.min(...texts.map((t) => t.length)) - reserved;
  if (room <= 0) return "";
  let s = texts[0]!.slice(-room);
  for (const t of texts) {
    let i = 0;
    const m = Math.min(s.length, t.length);
    while (i < m && s[s.length - 1 - i] === t[t.length - 1 - i]) i++;
    s = s.slice(s.length - i);
    if (!s) break;
  }
  return s;
}

/** Strip the shared affixes when present (identical treatment for corpus and queries). */
export function stripAffix(text: string, prefix: string, suffix: string): string {
  let t = text;
  if (prefix && t.startsWith(prefix)) t = t.slice(prefix.length);
  if (suffix && t.endsWith(suffix)) t = t.slice(0, t.length - suffix.length);
  return t.trim();
}

export interface Features {
  words: Set<string>;
  grams: Set<string>;
}

export function features(text: string): Features {
  const n = normText(text);
  const words = new Set<string>();
  for (const m of n.matchAll(/[\p{L}\p{N}]+/gu)) if (!STOPWORDS.has(m[0])) words.add(m[0]);
  const grams = new Set<string>();
  if (n.length > 0 && n.length < 3) grams.add(n);
  for (let i = 0; i + 3 <= n.length; i++) grams.add(n.slice(i, i + 3));
  return { words, grams };
}

export interface Idf {
  n: number;
  wordDf: Map<string, number>;
  gramDf: Map<string, number>;
}

export function buildIdf(docs: readonly Features[]): Idf {
  const wordDf = new Map<string, number>();
  const gramDf = new Map<string, number>();
  for (const d of docs) {
    for (const w of d.words) wordDf.set(w, (wordDf.get(w) ?? 0) + 1);
    for (const g of d.grams) gramDf.set(g, (gramDf.get(g) ?? 0) + 1);
  }
  return { n: docs.length, wordDf, gramDf };
}

/** w(f) = log((N + 0.5) / (df(f) + 0.5)) */
const weight = (n: number, df: number): number => Math.log((n + 0.5) / (df + 0.5));

function idfJaccard(a: Set<string>, b: Set<string>, df: Map<string, number>, n: number): number {
  let inter = 0;
  let union = 0;
  for (const f of a) {
    const w = weight(n, df.get(f) ?? 0);
    union += w;
    if (b.has(f)) inter += w;
  }
  for (const f of b) if (!a.has(f)) union += weight(n, df.get(f) ?? 0);
  return union > 0 ? inter / union : 0;
}

/** Eq. (C.1): max(IDF-Jaccard over words, IDF-Jaccard over char 3-grams). */
export function similarity(a: Features, b: Features, idf: Idf): number {
  return Math.max(
    idfJaccard(a.words, b.words, idf.wordDf, idf.n),
    idfJaccard(a.grams, b.grams, idf.gramDf, idf.n),
  );
}
