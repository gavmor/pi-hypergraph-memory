import { appendFileSync, mkdirSync, writeFileSync } from "node:fs";
import { mkdtemp, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve, sep } from "node:path";
import type { ExtensionAPI, ExtensionCommandContext } from "@earendil-works/pi-coding-agent";
import { isToolCallEventType } from "@earendil-works/pi-coding-agent";
import { StringEnum } from "@earendil-works/pi-ai";
import { Type } from "typebox";
import { serializeHypergraph } from "../src/core/compiler.js";
import {
  exactLabelScorer,
  exactSetScorer,
  multiLabelAtomicF1Scorer,
} from "../src/core/executor.js";
import {
  compileSpecFile,
  loadFrozen,
  readJsonl,
  readLabels,
  renderFrozen,
  writeJson,
} from "../src/core/io.js";
import { retrieveAndRender } from "../src/core/renderer.js";
import { runEvolutionarySearch, runOnlineStream } from "../src/core/search.js";
import type { HarnessConfig, RetrievalMode, RetrievalScorer } from "../src/core/types.js";
import { createExecutor, createPiCliBuilder } from "./pi-bridge.js";

const SCORERS = {
  exact: exactLabelScorer,
  set: exactSetScorer,
  f1: multiLabelAtomicF1Scorer,
} as const;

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
  /** Where headless builder turns are staged. Defaults to a fresh temp dir, away from the raw dataset and test splits. */
  workDir?: string;
  dataset?: string;
  executorModel: string; // "provider/model-id": frozen executor scoring candidates
  builderModel?: string; // pi --model pattern for headless builder turns
  builderThinking?: "off" | "minimal" | "low" | "medium" | "high" | "xhigh"; // pi --thinking for builder turns
  taskFamily?: "discriminative" | "generative" | "lawbench";
  search?: {
    seed?: number;
    mode?: RetrievalMode;
    retrievalScorer?: RetrievalScorer;
    labelFieldName?: string;
    /** exact: single label; set: exact label set; f1: atomic-label F1 (multi-label). Default exact. */
    scoring?: keyof typeof SCORERS;
    /** Constant overrides for ablations. */
    config?: Partial<HarnessConfig>;
    /** Hard cap on builder turns; set small for a first smoke run. */
    maxBuilderCalls?: number;
    /** Parallel executor calls per candidate evaluation. Default 4. */
    executorConcurrency?: number;
    maxStaleGenerations?: number;
  };
}

/** Shape of the JSON passed to /hkg-online. Relative paths resolve against the config file. */
interface OnlineConfig extends Omit<EvolveConfig, "trainPath" | "valPath" | "testPath" | "search"> {
  /** Labelled JSONL answered in file order; each label is revealed only after its item is scored. */
  streamPath: string;
  search?: Pick<
    NonNullable<EvolveConfig["search"]>,
    "retrievalScorer" | "labelFieldName" | "scoring" | "config"
  >;
}

function parseConfig<T>(raw: unknown, required: readonly string[]): T {
  if (!raw || typeof raw !== "object") throw new Error("config must be a JSON object");
  for (const k of required) {
    if (!(k in raw) || typeof (raw as Record<string, unknown>)[k] !== "string")
      throw new Error(`config.${k} must be a string`);
  }
  return raw as T;
}

/** What a long-running command is handed for its duration. */
interface Run {
  signal: AbortSignal;
  status: (text?: string) => void;
  /** Also written to stderr in print mode, which renders no notifications. */
  notify: (message: string, level: "info" | "warning" | "error") => void;
  /** Hide these paths from agent tools until the command ends. */
  lock: (paths: string[]) => void;
}

const STATE_TYPE = "harnesskg:state";
const PATH_TOOLS = new Set(["read", "edit", "write", "grep", "find", "ls"]);
const BASH_FALLBACK = /val_sel|test\.jsonl/i;

export default function harnessKgExtension(pi: ExtensionAPI) {
  let state: HarnessState = { activeGraphPath: null, lockedPaths: [] };
  let running: { command: string; ctl: AbortController } | null = null; // the in-flight /hkg-evolve or /hkg-online

  const persist = () => pi.appendEntry(STATE_TYPE, state);
  const isLocked = (target: string) =>
    state.lockedPaths.some((p) => target === p || target.startsWith(p + sep));

  pi.on("session_start", async (_event, ctx) => {
    for (const entry of ctx.sessionManager.getEntries()) {
      if (entry.type === "custom" && entry.customType === STATE_TYPE)
        state = entry.data as HarnessState;
    }
    ctx.ui.setStatus(
      "harnesskg",
      state.activeGraphPath ? `KG: ${state.activeGraphPath}` : undefined,
    );
  });

  pi.on("session_shutdown", () => running?.ctl.abort());

  // 1. Hard leakage guard: builder turns cannot inspect V_sel or test splits.
  pi.on("tool_call", async (event, ctx) => {
    if (state.lockedPaths.length === 0) return;
    const block = (what: string) => ({
      block: true,
      reason: `HarnessKG leakage guard: ${what} blocked; V_sel and test splits are hidden from the builder.`,
    });

    if (isToolCallEventType("bash", event)) {
      const cmd = event.input.command ?? "";
      if (state.lockedPaths.some((p) => cmd.includes(p)) || BASH_FALLBACK.test(cmd))
        return block("bash access to V_sel/test files");
      return;
    }
    if (PATH_TOOLS.has(event.toolName)) {
      const path = "path" in event.input ? event.input.path : undefined;
      if (typeof path === "string" && isLocked(resolve(ctx.cwd, path)))
        return block(`${event.toolName} of ${path}`);
    }
  });

  // 2. Native frozen-memory serving: retrieve + render for each user prompt, append to the system prompt.
  pi.on("before_agent_start", async (event) => {
    if (!state.activeGraphPath || event.messageType !== "user" || !event.prompt) return;
    const { graph, index } = await loadFrozen(state.activeGraphPath);
    const rendered = retrieveAndRender(graph, event.prompt, { index });
    if (!rendered.context) return;
    return {
      systemPrompt: `${event.systemPrompt}\n\n# Frozen HarnessKG memory\n\n${rendered.context}`,
    };
  });

  // 3. Tools exposed to the Pi agent
  pi.registerTool({
    name: "harnesskg_compile",
    label: "Compile HarnessKG Spec",
    description:
      "Normalize and deterministically compile kg_spec.json + train.jsonl into a hypergraph JSON artifact.",
    parameters: Type.Object({
      specPath: Type.String({ description: "Path to kg_spec.json" }),
      trainPath: Type.String({ description: "Path to train.jsonl" }),
      outPath: Type.String({ description: "Output path for compiled graph.json" }),
      closedLabelsPath: Type.Optional(
        Type.String({ description: "Optional labels.txt for closed-set canonicalization" }),
      ),
    }),
    async execute(_id, params, _signal, _onUpdate, ctx) {
      const abs = (p: string) => resolve(ctx.cwd, p);
      const stats = await compileSpecFile({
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
    description:
      "Run deterministic retrieval + rendering (Alg. C.1) for a query against a compiled graph.json.",
    parameters: Type.Object({
      graphPath: Type.String(),
      query: Type.String(),
      mode: Type.Optional(StringEnum(["hypergraph", "flat", "binarized"] as const)),
    }),
    async execute(_id, params, _signal, _onUpdate, ctx) {
      const mode =
        params.mode === "flat" || params.mode === "binarized" ? params.mode : "hypergraph";
      const { context, ...details } = await renderFrozen(
        resolve(ctx.cwd, params.graphPath),
        params.query,
        mode,
      );
      return { content: [{ type: "text", text: context }], details };
    },
  });

  // 4. Slash commands
  pi.registerCommand("hkg-evolve", {
    description: "Run HarnessKG evolutionary search: /hkg-evolve <config.json>",
    handler: launch("hkg-evolve", evolve),
  });

  pi.registerCommand("hkg-online", {
    description:
      "Run the streaming variant, answering each item before its label is revealed: /hkg-online <config.json>",
    handler: launch("hkg-online", online),
  });

  pi.registerCommand("hkg-stop", {
    description: "Cancel a running /hkg-evolve or /hkg-online (keeps the result so far)",
    handler: async (_args, ctx) => {
      if (!running) return ctx.ui.notify("No /hkg-evolve or /hkg-online is running", "info");
      running.ctl.abort();
      ctx.ui.notify(`Cancelling /${running.command}...`, "info");
    },
  });

  pi.registerCommand("hkg-freeze", {
    description: "Attach a frozen graph.json to this session: /hkg-freeze <graph.json>",
    handler: async (args, ctx) => {
      const path = resolve(ctx.cwd, args.trim());
      if (!args.trim()) return ctx.ui.notify("Usage: /hkg-freeze <graph.json>", "warning");
      try {
        await loadFrozen(path);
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
      const paths = args
        .split(/\s+/)
        .filter(Boolean)
        .map((p) => resolve(ctx.cwd, p));
      if (!paths.length)
        return ctx.ui.notify(`Locked: ${state.lockedPaths.join(", ") || "(none)"}`, "info");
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

  /** One config-driven run at a time, with its locks and status cleared however it ends. */
  async function runExclusive(
    command: string,
    ctx: ExtensionCommandContext,
    body: (run: Run) => Promise<void>,
  ): Promise<void> {
    if (running)
      return ctx.ui.notify(
        `/${running.command} is already running; /hkg-stop cancels it`,
        "warning",
      );
    const ctl = new AbortController();
    running = { command, ctl };
    const status = (text?: string) => ctx.ui.setStatus("harnesskg-run", text);
    // Print mode renders no notifications, so a failure there would exit 0 with no trace.
    const notify: Run["notify"] = (message, level) => {
      ctx.ui.notify(message, level);
      if (!ctx.hasUI) process.stderr.write(`[hkg] ${level}: ${message}\n`);
    };
    const priorLocks = state.lockedPaths;
    try {
      await body({
        signal: ctl.signal,
        status,
        notify,
        lock: (paths) => {
          state = { ...state, lockedPaths: [...new Set([...priorLocks, ...paths])] };
        },
      });
    } catch (e) {
      notify(`/${command} failed: ${e instanceof Error ? (e.stack ?? e.message) : e}`, "error");
    } finally {
      running = null;
      state = { ...state, lockedPaths: priorLocks };
      status(undefined);
    }
  }

  function launch(
    command: string,
    body: (configPath: string, ctx: ExtensionCommandContext, run: Run) => Promise<void>,
  ) {
    return async (args: string, ctx: ExtensionCommandContext): Promise<void> => {
      const configPath = args.trim();
      if (!configPath) return ctx.ui.notify(`Usage: /${command} <config.json>`, "warning");
      const run = runExclusive(command, ctx, (r) => body(resolve(ctx.cwd, configPath), ctx, r));
      // Pi does not dispatch another command while a handler is awaiting, so with a UI the run goes to
      // the background and the handler returns at once, keeping /hkg-stop reachable. Without a UI (print mode)
      // the process would exit on return, so wait. runExclusive reports its own errors.
      if (ctx.hasUI) {
        ctx.ui.notify(`/${command} started; /hkg-stop cancels it`, "info");
        void run.catch((e) =>
          ctx.ui.notify(`/${command} crashed: ${e instanceof Error ? e.message : e}`, "error"),
        );
      } else {
        await run;
      }
    };
  }

  /** Headless builder over a staged workspace, away from the raw dataset and any hidden split. */
  const builderFor = (
    cfg: Pick<
      EvolveConfig,
      "dataset" | "executorModel" | "builderModel" | "taskFamily" | "builderThinking"
    >,
    workRoot: string,
  ) =>
    createPiCliBuilder(pi, {
      workRoot,
      dataset: cfg.dataset ?? "dataset",
      executorModel: cfg.executorModel,
      builderModel: cfg.builderModel,
      taskFamily: cfg.taskFamily,
      thinking: cfg.builderThinking,
    });

  async function evolve(configPath: string, ctx: ExtensionCommandContext, run: Run): Promise<void> {
    const cfg = parseConfig<EvolveConfig>(JSON.parse(await readFile(configPath, "utf8")), [
      "trainPath",
      "valPath",
      "outDir",
      "executorModel",
    ]);
    const abs = (p: string) => resolve(dirname(configPath), p);
    const outDir = abs(cfg.outDir);
    // V_sel / test stay hidden from any agent turn while the search runs.
    run.lock([abs(cfg.valPath), ...(cfg.testPath ? [abs(cfg.testPath)] : [])]);

    const [train, val, labels] = await Promise.all([
      readJsonl(abs(cfg.trainPath)),
      readJsonl(abs(cfg.valPath)),
      cfg.labelsPath ? readLabels(abs(cfg.labelsPath)) : Promise.resolve(undefined),
    ]);
    // Builders run with filesystem tools, so their workspace must not sit next to val/test files.
    const workRoot = cfg.workDir ? abs(cfg.workDir) : await mkdtemp(join(tmpdir(), "hkg-work-"));
    mkdirSync(outDir, { recursive: true });
    const s = cfg.search ?? {};
    const result = await runEvolutionarySearch({
      trainRecords: train,
      validationRecords: val,
      ...(labels ? { closedLabels: labels } : {}),
      ...(s.seed !== undefined ? { seed: s.seed } : {}),
      ...(s.mode ? { mode: s.mode } : {}),
      ...(s.retrievalScorer ? { retrievalScorer: s.retrievalScorer } : {}),
      ...(s.labelFieldName ? { labelFieldName: s.labelFieldName } : {}),
      ...(s.config ? { config: s.config } : {}),
      ...(s.maxBuilderCalls !== undefined ? { maxBuilderCalls: s.maxBuilderCalls } : {}),
      ...(s.executorConcurrency !== undefined
        ? { executorConcurrency: s.executorConcurrency }
        : {}),
      ...(s.maxStaleGenerations !== undefined
        ? { maxStaleGenerations: s.maxStaleGenerations }
        : {}),
      signal: run.signal,
      scorer: SCORERS[s.scoring ?? "exact"],
      executor: createExecutor(ctx, cfg.executorModel),
      builder: builderFor(cfg, workRoot),
      onProgress: (p) => {
        run.status(`HKG gen ${p.generation} ${p.spent}/${p.budget}: ${p.message}`);
        // Print mode shows no status line, and a killed run writes no result: keep an on-disk trail.
        const { diagnostics, ...event } = p;
        const line = JSON.stringify({ t: new Date().toISOString(), ...event });
        appendFileSync(resolve(outDir, "progress.jsonl"), `${line}\n`);
        if (diagnostics)
          writeFileSync(
            resolve(outDir, "diagnostics.partial.json"),
            JSON.stringify(diagnostics, null, 2),
          );
        if (!ctx.hasUI) process.stderr.write(`[hkg] ${line}\n`);
      },
    });

    const { winner } = result;
    await writeJson(resolve(outDir, "kg_spec.json"), winner.spec);
    await writeJson(resolve(outDir, "graph.json"), serializeHypergraph(winner.graph));
    await writeJson(resolve(outDir, "search_result.json"), {
      specHash: winner.specHash,
      lineage: winner.lineage,
      selectionScore: result.winnerSelectionScore,
      rawValScore: result.winnerRawValScore,
      meanContextChars: winner.meanContextChars,
      candidatesEvaluated: result.candidatesEvaluated,
      spentEvaluations: result.spentEvaluations,
      budget: result.budget,
      archive: result.archive.map((c) => ({ specHash: c.specHash, lineage: c.lineage })),
      workRoot,
      diagnostics: result.diagnostics,
    });
    run.notify(
      `HarnessKG search ${run.signal.aborted ? "cancelled (best so far)" : "done"}: selection ${result.winnerSelectionScore.toFixed(3)} (raw ${result.winnerRawValScore.toFixed(3)}) in ${result.spentEvaluations}/${result.budget} calls -> ${resolve(outDir, "graph.json")}`,
      "info",
    );
    const d = result.diagnostics;
    run.notify(
      `HKG diagnostics: executor parsed ${d.executor.parsed}/${d.executor.calls} (${d.executor.repaired} repaired), traversal fired ${d.traversal.fired}/${d.traversal.scored}, builder ${d.builder.calls} calls / ${d.builder.proposed} specs (${d.builder.duplicates} duplicates); per-candidate detail and staged builder dirs (${workRoot}) in search_result.json`,
      "info",
    );
  }

  async function online(configPath: string, ctx: ExtensionCommandContext, run: Run): Promise<void> {
    const cfg = parseConfig<OnlineConfig>(JSON.parse(await readFile(configPath, "utf8")), [
      "streamPath",
      "outDir",
      "executorModel",
    ]);
    const abs = (p: string) => resolve(dirname(configPath), p);
    const outDir = abs(cfg.outDir);
    // The stream file holds labels of items not yet answered.
    run.lock([abs(cfg.streamPath)]);

    const [stream, labels] = await Promise.all([
      readJsonl(abs(cfg.streamPath)),
      cfg.labelsPath ? readLabels(abs(cfg.labelsPath)) : Promise.resolve(undefined),
    ]);
    const workRoot = cfg.workDir ? abs(cfg.workDir) : await mkdtemp(join(tmpdir(), "hkg-work-"));
    mkdirSync(outDir, { recursive: true });
    const s = cfg.search ?? {};
    const result = await runOnlineStream({
      stream,
      ...(labels ? { closedLabels: labels } : {}),
      ...(s.retrievalScorer ? { retrievalScorer: s.retrievalScorer } : {}),
      ...(s.labelFieldName ? { labelFieldName: s.labelFieldName } : {}),
      ...(s.config ? { config: s.config } : {}),
      signal: run.signal,
      scorer: SCORERS[s.scoring ?? "exact"],
      executor: createExecutor(ctx, cfg.executorModel),
      builder: builderFor(cfg, workRoot),
      onProgress: (p) => {
        run.status(
          `HKG online ${p.answered}/${p.total} mean ${p.meanScore.toFixed(3)}: ${p.message}`,
        );
        // One line per scored item and per builder turn, so a killed run still leaves its scores.
        const line = JSON.stringify({ t: new Date().toISOString(), ...p });
        appendFileSync(resolve(outDir, "progress.jsonl"), `${line}\n`);
        if (!ctx.hasUI) process.stderr.write(`[hkg] ${line}\n`);
      },
    });

    const { predictions, revisions } = result;
    await writeJson(resolve(outDir, "kg_spec.json"), result.finalSpec);
    await writeJson(resolve(outDir, "graph.json"), serializeHypergraph(result.finalGraph));
    await writeJson(resolve(outDir, "online_result.json"), {
      meanScore: result.meanScore,
      meanContextChars: result.meanContextChars,
      answered: predictions.length,
      total: stream.length,
      cancelled: result.cancelled,
      workRoot,
      revisions,
      predictions,
    });
    const failed = predictions.filter((p) => p.error !== undefined).length;
    run.notify(
      `HarnessKG stream ${result.cancelled ? "cancelled" : "done"}: mean ${result.meanScore.toFixed(3)} over ${predictions.length}/${stream.length} items, parsed ${predictions.filter((p) => p.parseOk).length}, executor failures ${failed}, builder revisions ${revisions.filter((r) => r.returned > 0).length}/${revisions.length} -> ${resolve(outDir, "online_result.json")}`,
      "info",
    );
  }
}
