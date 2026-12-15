import { ExponentialBackoff, TimeoutStrategy, handleAll, retry, timeout, wrap } from "cockatiel";
import { jsonrepair } from "jsonrepair";
import { z } from "zod";
import { normalizeLabelValue, normalizeText } from "./normalize.js";
import {
  DEFAULTS,
  type ExecutorCallOptions,
  type ExecutorFn,
  type ItemScorer,
  type LabelValue,
} from "./types.js";

export const formatExecutorPrompt = (context: string, input: string): string =>
  [
    "Solve the problem below based on the examples and lessons provided.",
    "",
    context,
    "",
    "**Problem:**",
    input,
    "",
    "**Instructions:**",
    "- Use the patterns, lessons, and warnings above when they apply.",
    "- Respond in JSON format.",
    "",
    '{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}',
  ].join("\n");

const ExecutorOutputSchema = z.object({
  reasoning: z.string().catch(""),
  final_answer: z
    .union([
      z.string(),
      z.array(z.coerce.string()).transform((a) => a.join(", ")),
      z.coerce.string(),
    ])
    .transform(normalizeText),
});

export function parseExecutorOutput(raw: string): {
  reasoning: string;
  finalAnswer: string;
  raw: string;
  /** A final_answer was recovered (possibly via jsonrepair). */
  parseOk: boolean;
  /** parseOk, but the reply was not strict JSON: fences, prose, quotes or commas needed repair. */
  repaired: boolean;
} {
  const strict = (() => {
    try {
      return ExecutorOutputSchema.safeParse(JSON.parse(raw)).success;
    } catch {
      return false;
    }
  })();
  const candidates = [raw];
  const first = raw.indexOf("{");
  const last = raw.lastIndexOf("}");
  if (first >= 0 && last > first) candidates.push(raw.slice(first, last + 1));

  for (const slice of candidates) {
    try {
      const parsed = ExecutorOutputSchema.safeParse(JSON.parse(jsonrepair(slice)));
      if (parsed.success) {
        return {
          reasoning: parsed.data.reasoning,
          finalAnswer: parsed.data.final_answer,
          raw,
          parseOk: true,
          repaired: !strict,
        };
      }
    } catch {
      // try next slice
    }
  }
  return { reasoning: "", finalAnswer: normalizeText(raw), raw, parseOk: false, repaired: false };
}

export function callExecutorWithRetry(
  executor: ExecutorFn,
  prompt: string,
  opts?: Partial<ExecutorCallOptions>,
): Promise<string> {
  // cockatiel only consults the signal between attempts; without this, an already-cancelled run still makes a call.
  if (opts?.signal?.aborted) return Promise.reject(opts.signal.reason);

  const callOpts: ExecutorCallOptions = {
    temperature: opts?.temperature ?? DEFAULTS.executorTemperature,
    maxTokens: opts?.maxTokens ?? DEFAULTS.executorMaxTokens,
    timeoutMs: opts?.timeoutMs ?? DEFAULTS.executorTimeoutMs,
    maxRetries: opts?.maxRetries ?? DEFAULTS.executorMaxRetries,
  };

  const policy = wrap(
    retry(handleAll, {
      maxAttempts: callOpts.maxRetries + 1,
      backoff: new ExponentialBackoff({ initialDelay: 500, maxDelay: 30_000 }),
    }),
    timeout(callOpts.timeoutMs, TimeoutStrategy.Aggressive),
  );

  return policy.execute(({ signal }) => executor(prompt, { ...callOpts, signal }), opts?.signal);
}

const splitSet = (s: string): Set<string> =>
  new Set(
    s
      .split(/[,;、\n]+/)
      .map((x) => normalizeText(x).toLowerCase())
      .filter(Boolean),
  );

export const exactLabelScorer: ItemScorer = (pred, gold) =>
  normalizeText(pred).toLowerCase() === (normalizeLabelValue(gold)[0] ?? "").toLowerCase() ? 1 : 0;

export const exactSetScorer: ItemScorer = (pred, gold) => {
  const p = splitSet(pred);
  const g = new Set(normalizeLabelValue(gold).map((x) => x.toLowerCase()));
  return p.size === g.size && [...g].every((x) => p.has(x)) ? 1 : 0;
};

export const multiLabelAtomicF1Scorer: ItemScorer = (pred: string, gold: LabelValue): number => {
  const p = splitSet(pred);
  const g = new Set(normalizeLabelValue(gold).map((x) => x.toLowerCase()));
  if (!p.size && !g.size) return 1;
  if (!p.size || !g.size) return 0;
  let tp = 0;
  for (const x of p) if (g.has(x)) tp++;
  return (2 * tp) / (p.size + g.size);
};
