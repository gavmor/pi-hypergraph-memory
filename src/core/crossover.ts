import * as R from "remeda";
import { normalizeSpec } from "./normalize.js";
import type { EvaluatedCandidate, HarnessConfig, KgSpec, LabelSpecBlock } from "./types.js";

export function selectLeastOverlappingPair(
  archive: readonly EvaluatedCandidate[],
  scoresByHash: Map<string, Map<number, number>>,
  itemIds: readonly number[],
): [EvaluatedCandidate, EvaluatedCandidate] | null {
  if (archive.length < 2) return null;

  const wins = archive.map(
    (c) => new Set(itemIds.filter((id) => (scoresByHash.get(c.specHash)?.get(id) ?? 0) > 0)),
  );

  const pairs = archive.flatMap((a, i) =>
    archive.slice(i + 1).map((b, off) => {
      const setA = wins[i]!;
      const setB = wins[i + 1 + off]!;
      let inter = 0;
      for (const id of setA) if (setB.has(id)) inter++;
      const union = setA.size + setB.size - inter;
      return {
        pair: [a, b] as [EvaluatedCandidate, EvaluatedCandidate],
        jaccard: union ? inter / union : 1,
        union,
      };
    }),
  );

  return (
    R.first(R.sortBy(pairs, [(p) => p.jaccard, "asc"], [(p) => p.union, "desc"]))?.pair ?? null
  );
}

export function crossoverSpecs(
  parentA: KgSpec,
  parentB: KgSpec,
  creditA: Map<string, number>,
  creditB: Map<string, number>,
  opts?: {
    closedLabels?: readonly string[];
    config?: Partial<HarnessConfig>;
    preferParent?: "A" | "B";
  },
): KgSpec {
  const prefer = opts?.preferParent ?? "A";
  const allLabels = R.sortBy(
    R.unique([...Object.keys(parentA.labels), ...Object.keys(parentB.labels)]),
    (l) => l,
  );

  const swappedFromB = new Set<string>();
  const labels: Record<string, LabelSpecBlock> = {};

  for (const label of allLabels) {
    const a = parentA.labels[label];
    const b = parentB.labels[label];
    const pickB =
      !a ||
      (Boolean(b) &&
        ((creditB.get(label) ?? 0) > (creditA.get(label) ?? 0) ||
          ((creditB.get(label) ?? 0) === (creditA.get(label) ?? 0) && prefer === "B")));
    const chosen = (pickB ? b : a)!;
    labels[label] = { cues: [...chosen.cues], distinguish: [...chosen.distinguish] };
    if (pickB) swappedFromB.add(label);
  }

  // Import disambiguation rules referring to swapped labels (Appendix C.5)
  for (const [label, block] of Object.entries(labels)) {
    const donor = swappedFromB.has(label) ? parentA.labels[label] : parentB.labels[label];
    if (!donor) continue;
    for (const d of donor.distinguish) {
      if (swappedFromB.has(label) || swappedFromB.has(d.against)) block.distinguish.push({ ...d });
    }
  }

  return normalizeSpec(
    {
      labels,
      exemplars: [...parentA.exemplars, ...parentB.exemplars],
      rules:
        prefer === "A"
          ? [...parentA.rules, ...parentB.rules]
          : [...parentB.rules, ...parentA.rules],
    },
    opts,
  );
}
