/**
 * Pi-specific implementations of the kernel's ExecutorFn / BuilderFn seams.
 * Everything vendor-coupled lives here; src/core stays Pi-free.
 */
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { BuilderFn, BuilderRequest, ExecutorFn, TrainingRecord } from "../src/core/types.js";

export const PACKAGE_ROOT = fileURLToPath(new URL("..", import.meta.url));

/** Frozen executor: direct provider call at temperature 0, independent of the interactive session. */
export function createExecutor(ctx: ExtensionContext, modelRef: string): ExecutorFn {
  const slash = modelRef.indexOf("/");
  const model = slash > 0 ? ctx.modelRegistry.find(modelRef.slice(0, slash), modelRef.slice(slash + 1)) : undefined;
  if (!model) throw new Error(`executorModel "${modelRef}" not found; expected "provider/model-id"`);
  return async (prompt, signal) => {
    const msg = await ctx.modelRegistry.complete(
      model,
      { messages: [{ role: "user", content: [{ type: "text", text: prompt }], timestamp: Date.now() }] },
      { temperature: 0, ...(signal ? { signal } : {}) },
    );
    if (msg.stopReason === "error") throw new Error(msg.errorMessage ?? "executor call failed");
    return msg.content.map((b) => (b.type === "text" ? b.text : "")).join("");
  };
}

export interface PiCliBuilderOptions {
  workRoot: string; // staged workspaces are created beneath this directory
  dataset: string;
  executorModel: string;
  builderModel?: string | undefined;
  taskFamily?: "discriminative" | "generative" | "lawbench" | undefined;
  timeoutMs?: number | undefined;
}

const jsonl = (rows: readonly TrainingRecord[]) =>
  rows.map((r) => JSON.stringify({ index: r.index, text: r.text, label: r.label })).join("\n") + "\n";

/**
 * Builder = isolated headless `pi -p` turn over a staged workspace. The workspace holds
 * ONLY what the builder may see (train.jsonl, labels.txt, and for mutation the parent
 * spec + F0 failure pack), so V_sel and test splits are unreachable by construction.
 */
export function createPiCliBuilder(pi: ExtensionAPI, o: PiCliBuilderOptions): BuilderFn {
  let turn = 0;
  const skill = join(PACKAGE_ROOT, "skills", "harnesskg-builder");

  return async (req: BuilderRequest, signal) => {
    const dir = join(o.workRoot, `${String(++turn).padStart(3, "0")}-${req.kind}`);
    await mkdir(dir, { recursive: true });
    await writeFile(join(dir, "train.jsonl"), jsonl(req.train));
    await writeFile(join(dir, "labels.txt"), req.labels.join("\n") + "\n");

    let template: string;
    let prompt: string;
    let outputs: string[];
    if (req.kind === "init") {
      template = "hkg-build.md";
      prompt = `/hkg-build "${o.dataset}" ${req.train.length} "${o.executorModel}"`;
      outputs = ["kg_spec.json"];
    } else {
      await writeFile(join(dir, "kg_spec.json"), JSON.stringify(req.parent, null, 2));
      if (req.kind === "mutate") {
        await writeFile(join(dir, "failures.json"), JSON.stringify(req.failures, null, 2));
        await writeFile(join(dir, "confusion_summary.txt"), req.confusionSummary + "\n");
        template = "hkg-mutate.md";
        prompt = `/hkg-mutate ${o.taskFamily ?? "discriminative"} ${req.variants}`;
        outputs = Array.from({ length: req.variants }, (_, i) => `kg_spec_variant_${i + 1}.json`);
      } else {
        template = "hkg-compress.md";
        prompt = `/hkg-compress ${req.ratios.map((r) => Math.round(r * 100)).join(" ")}`;
        outputs = req.ratios.map((r) => `kg_spec_compressed_${Math.round(r * 100)}.json`);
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
      prompt,
    ];
    const res = await pi.exec("pi", args, { cwd: dir, timeout: o.timeoutMs ?? 20 * 60_000, ...(signal ? { signal } : {}) });
    if (res.code !== 0) throw new Error(`builder turn failed (exit ${res.code}): ${res.stderr.slice(-400)}`);

    const specs: unknown[] = [];
    for (const name of outputs) {
      try {
        specs.push(JSON.parse(await readFile(join(dir, name), "utf8")));
      } catch {
        /* missing or malformed variant: skip */
      }
    }
    if (!specs.length) throw new Error(`builder wrote none of: ${outputs.join(", ")}`);
    return specs;
  };
}
