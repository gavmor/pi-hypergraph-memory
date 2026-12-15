import type { Rng } from "./rng.js";
import type { KgSpec } from "./types.js";

/**
 * Zero-LLM label-block recombination (Sec 3.4 / C.5). Each label present in both
 * parents takes its whole block (cues + distinguish rules) from one parent chosen by
 * a fair coin; labels in only one parent are inherited. Exemplars are the ordered
 * union; global rules come wholesale from one parent. Blocks are never mixed, so
 * per-label caps stay satisfied. Re-normalize the child before compiling.
 */
export function crossover(a: KgSpec, b: KgSpec, rng: Rng): KgSpec {
  const labels: KgSpec["labels"] = {};
  for (const name of new Set([...Object.keys(a.labels), ...Object.keys(b.labels)])) {
    const from = a.labels[name] && b.labels[name] ? (rng() < 0.5 ? a : b) : a.labels[name] ? a : b;
    const block = from.labels[name]!;
    labels[name] = { cues: [...block.cues], distinguish: block.distinguish.map((d) => ({ ...d })) };
  }
  return {
    labels,
    exemplars: [...new Set([...a.exemplars, ...b.exemplars])],
    rules: [...(rng() < 0.5 ? a : b).rules],
  };
}
