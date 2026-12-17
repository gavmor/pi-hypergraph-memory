/**
 * Pi-specific implementations of the kernel's ExecutorFn / BuilderFn seams.
 * Everything vendor-coupled lives here; src/core stays Pi-free.
 */
import { existsSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { basename, join } from "node:path";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { normalizeLabelValue } from "../src/core/normalize.js";
import type { BuilderFn, ExecutorFn, KgSpec, LabeledRecord } from "../src/core/types.js";

export const PACKAGE_ROOT = fileURLToPath(new URL("..", import.meta.url));

/** Frozen executor: direct provider call, independent of the interactive session. Retry/timeout are applied by the kernel. */
export function createExecutor(ctx: ExtensionContext, modelRef: string): ExecutorFn {
  // Older Pi hosts lack this API; discovering that after a multi-minute builder turn wastes the run.
  if (typeof ctx.modelRegistry.complete !== "function")
    throw new Error(
      "this Pi host has no modelRegistry.complete(); run with @earendil-works/pi-coding-agent >= 1.10 (node_modules/.bin/pi)",
    );
  const slash = modelRef.indexOf("/");
  const model =
    slash > 0
      ? ctx.modelRegistry.find(modelRef.slice(0, slash), modelRef.slice(slash + 1))
      : undefined;
  if (!model)
    throw new Error(`executorModel "${modelRef}" not found; expected "provider/model-id"`);
  return async (prompt, o) => {
    const msg = await ctx.modelRegistry.complete(
      model,
      {
        messages: [
          { role: "user", content: [{ type: "text", text: prompt }], timestamp: Date.now() },
        ],
      },
      {
        temperature: o.temperature,
        maxTokens: o.maxTokens,
        ...(o.signal ? { signal: o.signal } : {}),
      },
    );
    if (msg.stopReason === "error") throw new Error(msg.errorMessage ?? "executor call failed");
    return msg.content.map((b) => (b.type === "text" ? b.text : "")).join("");
  };
}

/** Seed builds use different emphases so the initial pool is diverse (indexed by `directiveIndex`). */
const BUILD_DIRECTIVES = [
  "balanced coverage of every label",
  "sharp discriminative cues for the most confusable labels",
  "prototypical and boundary exemplars",
  "concise, high-precision global rules",
] as const;

export interface PiCliBuilderOptions {
  workRoot: string; // staged workspaces are created beneath this directory
  dataset: string;
  executorModel: string;
  builderModel?: string | undefined;
  taskFamily?: "discriminative" | "generative" | "lawbench" | undefined;
  /** pi --thinking level for builder turns; authoring turns are slow, and lower levels cut minutes per turn. */
  thinking?: "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | undefined;
  timeoutMs?: number | undefined;
}

const jsonl = (rows: readonly LabeledRecord[]) =>
  rows.map((r) => JSON.stringify({ index: r.index, text: r.text, label: r.label })).join("\n") +
  "\n";

/**
 * Re-invoke the Pi that is running this extension, not whatever `pi` is first on PATH: an older PATH Pi
 * does not expand `${n:-default}` in prompt templates, so builder turns silently ignored their arguments.
 * Mirrors getPiInvocation in Pi's examples/extensions/subagent.
 */
export function getPiInvocation(args: string[]): { command: string; args: string[] } {
  const script = process.argv[1];
  // Bun-compiled binaries report an embedded entry such as "/$bunfs/root/..." (POSIX) or "B:/~BUN/root/..." (Windows).
  const embedded =
    script !== undefined &&
    (script.startsWith("/$bunfs/root/") || /^[A-Za-z]:[\\/]~BUN[\\/]root[\\/]/.test(script));
  if (script && !embedded && existsSync(script))
    return { command: process.execPath, args: [script, ...args] };
  const exec = basename(process.execPath).toLowerCase();
  if (!/^(node|bun)(\.exe)?$/.test(exec)) return { command: process.execPath, args };
  return { command: "pi", args };
}

const DEFAULT_MUTATION_VARIANTS = 3;
const COMPRESS_PERCENTS = [10, 20, 30];

/**
 * Builder = isolated headless `pi -p` turn over a staged workspace. The workspace holds
 * ONLY what the builder may see (train.jsonl, labels.txt, and for mutation the parent
 * spec + F0 failure pack), so V_sel and test splits are unreachable by construction.
 */
export function createPiCliBuilder(pi: ExtensionAPI, o: PiCliBuilderOptions): BuilderFn {
  let turn = 0;
  const skill = join(PACKAGE_ROOT, "skills", "harnesskg-builder");

  return async (req) => {
    const dir = join(o.workRoot, `${String(++turn).padStart(3, "0")}-${req.operator}`);
    await mkdir(dir, { recursive: true });
    const labels = req.closedLabels?.length
      ? req.closedLabels
      : [...new Set(req.trainRecords.flatMap((r) => normalizeLabelValue(r.label)))];
    await writeFile(join(dir, "train.jsonl"), jsonl(req.trainRecords));
    await writeFile(join(dir, "labels.txt"), labels.join("\n") + "\n");

    let template: string;
    let prompt: string;
    let outputs: string[];
    if (req.operator === "build") {
      const directive = BUILD_DIRECTIVES[(req.directiveIndex ?? 0) % BUILD_DIRECTIVES.length]!;
      template = "hkg-build.md";
      prompt = `/hkg-build "${o.dataset}" ${req.trainRecords.length} "${o.executorModel}" "${directive}"`;
      outputs = ["kg_spec.json"];
    } else {
      if (!req.parentSpec) throw new Error(`${req.operator} requires parentSpec`);
      await writeFile(join(dir, "kg_spec.json"), JSON.stringify(req.parentSpec, null, 2));
      if (req.operator === "mutate") {
        const pack = req.failurePack ?? { failures: [], confusionPairs: [] };
        await writeFile(join(dir, "failures.json"), JSON.stringify(pack.failures, null, 2));
        await writeFile(
          join(dir, "confusion_summary.txt"),
          pack.confusionPairs.map((p) => `${p.count}x ${p.gold} -> ${p.predicted}`).join("\n") +
            "\n",
        );
        const variants = req.variantCount ?? DEFAULT_MUTATION_VARIANTS;
        template = "hkg-mutate.md";
        prompt = `/hkg-mutate ${o.taskFamily ?? "discriminative"} ${variants}`;
        outputs = Array.from({ length: variants }, (_, i) => `kg_spec_variant_${i + 1}.json`);
      } else {
        template = "hkg-compress.md";
        prompt = `/hkg-compress ${COMPRESS_PERCENTS.join(" ")}`;
        outputs = COMPRESS_PERCENTS.map((p) => `kg_spec_compressed_${p}.json`);
      }
    }

    const args = [
      "-p",
      "--no-session",
      "--no-extensions",
      "--no-context-files",
      "--no-skills",
      "--no-prompt-templates",
      "--skill",
      skill,
      "--prompt-template",
      join(PACKAGE_ROOT, "prompts", template),
      "--tools",
      "read,write",
      ...(o.builderModel ? ["--model", o.builderModel] : []),
      ...(o.thinking ? ["--thinking", o.thinking] : []),
      prompt,
    ];
    const invocation = getPiInvocation(args);
    const res = await pi.exec(invocation.command, invocation.args, {
      cwd: dir,
      timeout: o.timeoutMs ?? 20 * 60_000,
      ...(req.signal ? { signal: req.signal } : {}),
    });
    // Names only, never values: enough to tell an env-propagation problem from an auth race inside the child.
    const keyVars = Object.keys(process.env)
      .filter((k) => /_API_KEY$/.test(k))
      .sort();
    const envNote = `exit ${res.code}; API key env present: ${keyVars.join(", ") || "none"}`;
    if (/No API key found/i.test(res.stderr + res.stdout)) {
      // pi.exec children inherit the environment of the process running this extension, not a login shell's.
      throw Object.assign(
        new Error(
          `builder subprocess has no API key${o.builderModel ? ` for ${o.builderModel}` : ""} (${envNote}). Export the provider key in the environment of the process that runs /hkg-evolve or /hkg-online, or store it once with pi's /login. stderr: ${res.stderr.slice(-1000)}`,
        ),
        { fatal: true },
      );
    }
    if (res.code !== 0) {
      throw new Error(`builder turn failed (${envNote}): ${res.stderr.slice(-2000)}`);
    }

    // Raw builder JSON; the kernel normalizes (and caps) every spec before use.
    const specs: KgSpec[] = [];
    for (const name of outputs) {
      try {
        specs.push(JSON.parse(await readFile(join(dir, name), "utf8")) as KgSpec);
      } catch {
        /* missing or malformed variant: skip */
      }
    }
    if (!specs.length) throw new Error(`builder wrote none of: ${outputs.join(", ")}`);
    return specs;
  };
}
