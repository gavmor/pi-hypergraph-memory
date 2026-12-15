import MiniSearch from "minisearch";
import { trigram } from "n-gram";
import { eng, removeStopwords } from "stopword";
import type { RetrievalScorer, ScoredId } from "./types.js";

export function computeSharedAffixes(texts: readonly string[]): { prefix: string; suffix: string } {
  if (texts.length < 2) return { prefix: "", suffix: "" };

  let prefix = texts[0]!;
  for (const t of texts.slice(1)) {
    let i = 0;
    while (i < prefix.length && i < t.length && prefix[i] === t[i]) i++;
    prefix = prefix.slice(0, i);
    if (!prefix) break;
  }

  const trimmed = texts.map((t) => t.slice(prefix.length));
  let suffix = trimmed[0]!;
  for (const t of trimmed.slice(1)) {
    let k = 0;
    while (k < suffix.length && k < t.length && suffix.at(-1 - k) === t.at(-1 - k)) k++;
    suffix = suffix.slice(suffix.length - k);
    if (!suffix) break;
  }

  return { prefix, suffix };
}

export function stripAffixes(text: string, prefix: string, suffix: string): string {
  let out = prefix && text.startsWith(prefix) ? text.slice(prefix.length) : text;
  if (suffix && out.endsWith(suffix) && out.length >= suffix.length) {
    out = out.slice(0, -suffix.length);
  }
  return out.trim();
}

export const tokenizeWords = (text: string): Set<string> =>
  new Set(removeStopwords(text.toLowerCase().match(/[\p{L}\p{N}_]+/gu) ?? [], eng));

export const extractChar3Grams = (text: string): Set<string> => {
  const norm = text.toLowerCase().replace(/\s+/g, " ").trim();
  if (!norm) return new Set();
  return new Set(norm.length < 3 ? [norm] : trigram(norm));
};

export interface TextRanker {
  rankAll(query: string): ScoredId[];
}

export function createTextRanker(
  entries: ReadonlyArray<{ id: string; text: string }>,
  scorer: RetrievalScorer = "idf-jaccard",
): TextRanker {
  if (scorer === "bm25") {
    const ms = new MiniSearch<{ id: string; text: string }>({
      fields: ["text"],
      idField: "id",
      tokenize: (t) => Array.from(tokenizeWords(t)),
    });
    ms.addAll([...entries]);
    const allIds = entries.map((e) => e.id);

    return {
      rankAll(query: string): ScoredId[] {
        const hits = new Map(ms.search(query).map((r) => [String(r.id), r.score]));
        return allIds
          .map((id, idx) => ({ id, score: hits.get(id) ?? 0, idx }))
          .sort((a, b) => b.score - a.score || a.idx - b.idx)
          .map(({ id, score }) => ({ id, score }));
      },
    };
  }

  // Default: Eq. (C.1) max(IDF-Jaccard_words, IDF-Jaccard_3grams)
  const wordDf = new Map<string, number>();
  const gramDf = new Map<string, number>();
  const docs = entries.map((e, idx) => {
    const words = tokenizeWords(e.text);
    const grams = extractChar3Grams(e.text);
    for (const w of words) wordDf.set(w, (wordDf.get(w) ?? 0) + 1);
    for (const g of grams) gramDf.set(g, (gramDf.get(g) ?? 0) + 1);
    return { id: e.id, words, grams, idx };
  });

  const n = Math.max(1, docs.length);
  const wJaccard = (a: Set<string>, b: Set<string>, df: Map<string, number>): number => {
    if (!a.size || !b.size) return 0;
    let inter = 0;
    let union = 0;
    const weight = (f: string) => Math.max(0, Math.log((n + 0.5) / ((df.get(f) ?? 0) + 0.5)));
    for (const f of a) {
      const w = weight(f);
      union += w;
      if (b.has(f)) inter += w;
    }
    for (const f of b) {
      if (!a.has(f)) union += weight(f);
    }
    return union > 0 ? inter / union : 0;
  };

  return {
    rankAll(query: string): ScoredId[] {
      const qWords = tokenizeWords(query);
      const qGrams = extractChar3Grams(query);
      return docs
        .map((d) => ({
          id: d.id,
          score: Math.max(wJaccard(qWords, d.words, wordDf), wJaccard(qGrams, d.grams, gramDf)),
          idx: d.idx,
        }))
        .sort((a, b) => b.score - a.score || a.idx - b.idx)
        .map(({ id, score }) => ({ id, score }));
    },
  };
}
