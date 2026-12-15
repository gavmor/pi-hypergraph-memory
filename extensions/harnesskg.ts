import { dirname, resolve, sep } from "node:path";
import { readFile } from "node:fs/promises";
import type { ExtensionAPI, ExtensionCommandContext } from "@earendil-works/pi-coding-agent";
import { isToolCallEventType } from "@earendil-works/pi-coding-agent";
import { StringEnum } from "@earendil-works/pi-ai";
import { Type } from "typebox";
import { compileSpec, loadGraph, readJsonl, readLabels, retrieveAndRender, writeJson } from "../src/core/io.js";
import { render } from "../src/core/renderer.js";
import { retrieve } from "../src/core/retriever.js";
import { runEvolutionLoop } from "../src/core/search.js";
import type { SearchConfig } from "../src/core/types.js";
import { createExecutor, createPiCliBuilder } from "./pi-bridge.js";

interface HarnessState {
  activeGraphPath: string | null;
  lockedPaths: string[]; // V_sel and test splits blocked during authoring
}

/** Shape of the JSON passed to /hkg-evolve. Relative paths resolve against the config file. */
interface EvolveConfig {
  trainPath: string;
  valPath: string;
  testPath?: string;
  labelsPath?: string;
  outDir: string;
  dataset?: string;
  executorModel: string; // "provider/model-id": frozen executor scoring candidates
  builderModel?: string; // pi --model pattern for headless builder turns
  taskFamily?: "discriminative" | "generative" | "lawbench";
  search?: SearchConfig;
}

function parseEvolveConfig(raw: unknown): EvolveConfig {
  if (!raw || typeof raw !== "object") throw new Error("config must be a JSON object");
  for (const k of ["trainPath", "valPath", "outDir", "executorModel"]) {
    if (!(k in raw) || typeof (raw as Record<string, unknown>)[k] !== "string") throw new Error(`config.${k} must be a string`);
  }
  return raw as EvolveConfig;
}

const STATE_TYPE = "harnesskg:state";
const PATH_TOOLS = new Set(["read", "edit", "write", "grep", "find", "ls"]);
const BASH_FALLBACK = /val_sel|test\.jsonl/i;

export default function harnessKgExtension(pi: ExtensionAPI) {
  let state: HarnessState = { activeGraphPath: null, lockedPaths: [] };

  const persist = () => pi.appendEntry(STATE_TYPE, state);
  const isLocked = (target: string) => state.lockedPaths.some((p) => target === p || target.startsWith(p + sep));

  pi.on("session_start", async (_event, ctx) => {
    for (const entry of ctx.sessionManager.getEntries()) {
      if (entry.type === "custom" && entry.customType === STATE_TYPE) state = entry.data as HarnessState;
    }
    ctx.ui.setStatus("harnesskg", state.activeGraphPath ? `KG: ${state.activeGraphPath}` : undefined);
  });

  // 1. Hard leakage guard: builder turns cannot inspect V_sel or test splits.
  pi.on("tool_call", async (event, ctx) => {
    if (state.lockedPaths.length === 0) return;
    const block = (what: string) => ({ block: true, reason: `HarnessKG leakage guard: ${what} blocked; V_sel and test splits are hidden from the builder.` });

    if (isToolCallEventType("bash", event)) {
      const cmd = event.input.command ?? "";
      if (state.lockedPaths.some((p) => cmd.includes(p)) || BASH_FALLBACK.test(cmd)) return block("bash access to V_sel/test files");
      return;
    }
    if (PATH_TOOLS.has(event.toolName)) {
      const path = "path" in event.input ? event.input.path : undefined;
      if (typeof path === "string" && isLocked(resolve(ctx.cwd, path))) return block(`${event.toolName} of ${path}`);
    }
  });

  // 2. Native frozen-memory serving: retrieve + render for each user prompt, append to the system prompt.
  pi.on("before_agent_start", async (event) => {
    if (!state.activeGraphPath || event.messageType !== "user" || !event.prompt) return;
    const rendered = render(retrieve(await loadGraph(state.activeGraphPath), event.prompt));
    if (!rendered.context) return;
    return { systemPrompt: `${event.systemPrompt}\n\n# Frozen HarnessKG memory\n\n${rendered.context}` };
  });

  // 3. Tools exposed to the Pi agent
  pi.registerTool({
    name: "harnesskg_compile",
    label: "Compile HarnessKG Spec",
    description: "Normalize and deterministically compile kg_spec.json + train.jsonl into a hypergraph JSON artifact.",
    parameters: Type.Object({
      specPath: Type.String({ description: "Path to kg_spec.json" }),
      trainPath: Type.String({ description: "Path to train.jsonl" }),
      outPath: Type.String({ description: "Output path for compiled graph.json" }),
      closedLabelsPath: Type.Optional(Type.String({ description: "Optional labels.txt for closed-set canonicalization" })),
    }),
    async execute(_id, params, _signal, _onUpdate, ctx) {
      const abs = (p: string) => resolve(ctx.cwd, p);
      const stats = await compileSpec({
        specPath: abs(params.specPath),
        trainPath: abs(params.trainPath),
        outPath: abs(params.outPath),
        closedLabelsPath: params.closedLabelsPath ? abs(params.closedLabelsPath) : undefined,
      });
      return { content: [{ type: "text", text: JSON.stringify(stats, null, 2) }], details: stats };
    },
  });

  pi.registerTool({
    name: "harnesskg_render",
    label: "Render HarnessKG Context",
    description: "Run deterministic retrieval + rendering (Alg. C.1) for a query against a compiled graph.json.",
    parameters: Type.Object({
      graphPath: Type.String(),
      query: Type.String(),
      mode: Type.Optional(StringEnum(["hypergraph", "flat", "binarized"] as const)),
    }),
    async execute(_id, params, _signal, _onUpdate, ctx) {
      const mode = params.mode === "flat" || params.mode === "binarized" ? params.mode : "hypergraph";
      const rendered = await retrieveAndRender(resolve(ctx.cwd, params.graphPath), params.query, mode);
      return { content: [{ type: "text", text: rendered.context }], details: rendered.trace };
    },
  });

  // 4. Slash commands
  pi.registerCommand("hkg-evolve", {
    description: "Run HarnessKG evolutionary search: /hkg-evolve <search-config.json>",
    handler: async (args, ctx) => {
      const configPath = args.trim();
      if (!configPath) {
        ctx.ui.notify("Usage: /hkg-evolve <search-config.json>", "warning");
        return;
      }
      await runWithStatus(resolve(ctx.cwd, configPath), ctx);
    },
  });

  pi.registerCommand("hkg-freeze", {
    description: "Attach a frozen graph.json to this session: /hkg-freeze <graph.json>",
    handler: async (args, ctx) => {
      const path = resolve(ctx.cwd, args.trim());
      if (!args.trim()) return ctx.ui.notify("Usage: /hkg-freeze <graph.json>", "warning");
      try {
        await loadGraph(path);
      } catch (e) {
        return ctx.ui.notify(`Cannot load ${path}: ${e instanceof Error ? e.message : e}`, "error");
      }
      state = { ...state, activeGraphPath: path };
      persist();
      ctx.ui.setStatus("harnesskg", `KG: ${path}`);
      ctx.ui.notify(`Loaded frozen HarnessKG artifact: ${path}`, "info");
    },
  });

  pi.registerCommand("hkg-unfreeze", {
    description: "Detach the frozen graph from this session",
    handler: async (_args, ctx) => {
      state = { ...state, activeGraphPath: null };
      persist();
      ctx.ui.setStatus("harnesskg", undefined);
      ctx.ui.notify("HarnessKG memory detached", "info");
    },
  });

  pi.registerCommand("hkg-lock", {
    description: "Hide V_sel/test paths from tools this session: /hkg-lock <path>...",
    handler: async (args, ctx) => {
      const paths = args.split(/\s+/).filter(Boolean).map((p) => resolve(ctx.cwd, p));
      if (!paths.length) return ctx.ui.notify(`Locked: ${state.lockedPaths.join(", ") || "(none)"}`, "info");
      state = { ...state, lockedPaths: [...new Set([...state.lockedPaths, ...paths])] };
      persist();
      ctx.ui.notify(`Leakage guard locked ${paths.length} path(s)`, "info");
    },
  });

  pi.registerCommand("hkg-unlock", {
    description: "Clear all leakage-guard locks",
    handler: async (_args, ctx) => {
      state = { ...state, lockedPaths: [] };
      persist();
      ctx.ui.notify("Leakage guard cleared", "info");
    },
  });

  async function runWithStatus(configPath: string, ctx: ExtensionCommandContext): Promise<void> {
    const status = (text?: string) => ctx.ui.setStatus("harnesskg-evolve", text);
    const priorLocks = state.lockedPaths;
    try {
      const cfg = parseEvolveConfig(JSON.parse(await readFile(configPath, "utf8")));
      const base = dirname(configPath);
      const abs = (p: string) => resolve(base, p);
      const outDir = abs(cfg.outDir);
      // V_sel / test stay hidden from any agent turn while the search runs.
      state = { ...state, lockedPaths: [...new Set([...priorLocks, abs(cfg.valPath), ...(cfg.testPath ? [abs(cfg.testPath)] : [])])] };

      const [train, val, labels] = await Promise.all([
        readJsonl(abs(cfg.trainPath)),
        readJsonl(abs(cfg.valPath)),
        cfg.labelsPath ? readLabels(abs(cfg.labelsPath)) : Promise.resolve(undefined),
      ]);
      const result = await runEvolutionLoop(
        {
          train,
          val,
          ...(labels ? { labels } : {}),
          executor: createExecutor(ctx, cfg.executorModel),
          builder: createPiCliBuilder(pi, {
            workRoot: resolve(outDir, "work"),
            dataset: cfg.dataset ?? "dataset",
            executorModel: cfg.executorModel,
            builderModel: cfg.builderModel,
            taskFamily: cfg.taskFamily,
          }),
          onProgress: (e) => status(`HKG ${e.spent}/${e.budget}: ${e.message}`),
        },
        cfg.search ?? {},
      );

      await writeJson(resolve(outDir, "kg_spec.json"), result.best.spec);
      await writeJson(resolve(outDir, "graph.json"), result.best.graph);
      await writeJson(resolve(outDir, "search_result.json"), { ...result, best: result.best.summary });
      ctx.ui.notify(
        `HarnessKG search done: V_sel ${result.best.summary.vselMean.toFixed(3)} in ${result.spent}/${result.budget} calls -> ${resolve(outDir, "graph.json")}`,
        "info",
      );
    } catch (e) {
      ctx.ui.notify(`/hkg-evolve failed: ${e instanceof Error ? e.message : e}`, "error");
    } finally {
      state = { ...state, lockedPaths: priorLocks };
      status(undefined);
    }
  }
}
