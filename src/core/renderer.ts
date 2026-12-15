import { DEFAULTS, type Config, type Rendered, type RenderedBlock, type Retrieval } from "./types.js";

const HEADERS = {
  guide: "Diagnostic guide (distilled from the training set):",
  rules: "Key discriminative rules:",
  examples: "Example cases from the training set:",
  boundary: "Look-alike cases near decision boundaries:",
} as const;

const SEP = "\n\n";

/**
 * Greedy whole-block renderer (Sec 3.3 / D.1). Sections are admitted in a fixed
 * order within `contextBudgetChars`; the guide is additionally capped at
 * `playbookBudgetChars`. An item is admitted whole or skipped — never truncated.
 * Examples are admitted closest-first but DISPLAYED by ascending similarity so the
 * best match sits directly above the executor's `**Problem:**`.
 */
export function render(r: Retrieval, cfg: Config = DEFAULTS): Rendered {
  const sections: string[] = [];
  const blocks: RenderedBlock[] = [];
  let used = 0;

  const emit = (name: RenderedBlock["name"], items: string[], cap: number, displayReversed = false) => {
    const room = Math.min(cap, cfg.contextBudgetChars - used - (sections.length ? SEP.length : 0));
    const header = HEADERS[name];
    let size = header.length;
    const admitted: string[] = [];
    for (const item of items) {
      const add = item.length + 1; // newline
      if (size + add > room) continue;
      admitted.push(item);
      size += add;
    }
    blocks.push({ name, offered: items.length, admitted: admitted.length, chars: admitted.length ? size : 0 });
    if (!admitted.length) return;
    if (displayReversed) admitted.reverse();
    sections.push(`${header}\n${admitted.join("\n")}`);
    used += size + (sections.length > 1 ? SEP.length : 0);
  };

  emit(
    "guide",
    r.guide.map((g) => `- **${g.label}**: ${g.cues.join("; ")}`),
    cfg.playbookBudgetChars,
  );
  emit("rules", r.rules.map((x) => `- ${x}`), Infinity);
  // r.examples is descending by similarity: admit closest first, display ascending.
  emit(
    "examples",
    r.examples.map((e) => `Case: ${e.text}\nLabel: ${e.labels.join(", ")}`),
    Infinity,
    true,
  );
  emit(
    "boundary",
    r.boundary.map(
      (b) =>
        `- Resembles **${b.label}** but is **${b.against}**${b.rule ? `: ${b.rule}` : ""}\n  Case: ${b.text}\n  Label: ${b.against}`,
    ),
    Infinity,
  );

  const context = sections.join(SEP);
  return { context, chars: context.length, blocks };
}
