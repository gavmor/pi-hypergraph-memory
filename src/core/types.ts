/**
 * Shared types and the single immutable constants table for the HarnessKG kernel.
 * No Pi imports anywhere under src/core.
 */

export const DEFAULTS = Object.freeze({
  // Table C.2: Specification caps
  maxCuesPerLabel: 12,
  maxCueChars: 200,
  maxDistinguishPerLabel: 8,
  maxDistinguishChars: 300,
  maxGlobalRules: 12,
  maxGlobalRulesRendered: 8,
  maxGlobalRuleChars: 300,

  // Table C.3: Compiler defaults
  cueEdgeConfidence: 0.9,
  confusionEdgeConfidence: 1.0,
  exemplarEdgeConfidence: 1.0,

  // Table C.4: Retrieval & rendering constants
  contextBudgetChars: 9_000,
  playbookBudgetChars: 4_500,
  maxPlaybookLabels: 30,
  maxExemplarsPerLabel: 2,
  maxLabelsCovered: 14,
  maxExemplarsTotal: 22,
  maxHops: 2,
  hyperedgeBudget: 24,
  exemplarSeeds: 8,
  cueSeeds: 6,
  candidateLabelsExpanded: 2,
  maxBoundaryCases: 4,
  confusionDensityThreshold: 0.5,

  // Section 3.4 & C.5: Search constants
  minibatchSize: 10,
  maxFoldSize: 25,
  crossoverProb: 0.6,
  shrinkagePseudoCount: 8,
  maxFailurePackItems: 40,
  maxConfusionPairs: 20,
  budgetMultiplier: 9, // B = 9 * |V|
} as const);

/** Mutable-shaped view of DEFAULTS; ablations pass a Partial<Config> override. */
export type Config = { -readonly [K in keyof typeof DEFAULTS]: number };

export function resolveConfig(overrides: Partial<Config> = {}): Config {
  return { ...DEFAULTS, ...overrides };
}

/** Retrieval ablations: full hypergraph, flat (no traversal/boundary), binarized hyperedges. */
export type RetrievalMode = "hypergraph" | "flat" | "binarized";

// ---------------------------------------------------------------------------
// Spec σ
// ---------------------------------------------------------------------------

export interface TrainingRecord {
  index: number;
  text: string;
  label: string | string[]; // string[] for multi-label tasks like LawBench
}

export interface KgSpec {
  labels: Record<
    string,
    {
      cues: string[];
      distinguish: Array<{ against: string; rule: string }>;
    }
  >;
  exemplars: number[]; // Indices into train.jsonl; compiler binds true training label
  rules: string[];
}

// ---------------------------------------------------------------------------
// Graph G
// ---------------------------------------------------------------------------

export type NodeType = "label" | "concept" | "error_pattern" | "example" | "lesson";
export type EdgeType = "supports_label" | "confusion_cluster";

export interface GraphNode {
  id: string;
  type: NodeType;
  text: string;
  meta?: Record<string, unknown>;
}

export interface GraphEdge {
  id: string;
  type: EdgeType;
  nodes: string[]; // n-ary participant node IDs
  confidence: number;
  frequency: number;
  age: number; // 0 for offline compiled graphs
  source: string;
}

export interface HyperGraph {
  specHash: string;
  sharedPrefix: string;
  sharedSuffix: string;
  nodes: Record<string, GraphNode>;
  edges: GraphEdge[];
}

// ---------------------------------------------------------------------------
// Retrieval / rendering
// ---------------------------------------------------------------------------

export interface RetrievedExample {
  id: string;
  text: string; // affix-stripped
  labels: string[];
  similarity: number;
}

export interface BoundaryCase {
  label: string; // the candidate label the query resembles
  against: string; // the look-alike's label
  rule: string;
  exampleId: string;
  text: string;
  similarity: number;
}

export interface Retrieval {
  /** Examples ordered by DESCENDING similarity (renderer admits in this order, displays ascending). */
  examples: RetrievedExample[];
  guide: Array<{ label: string; cues: string[] }>;
  rules: string[];
  boundary: BoundaryCase[];
  trace: RetrievalTrace;
}

export interface RetrievalTrace {
  mode: RetrievalMode;
  strippedQuery: string;
  candidateLabels: Array<{ label: string; score: number }>;
  confusionDensity: number;
  traversal: {
    ran: boolean;
    skipped?: string;
    hops: Array<{ hop: number; cap: number; admitted: number }>;
    edges: string[];
  };
}

export interface RenderedBlock {
  name: "guide" | "rules" | "examples" | "boundary";
  offered: number;
  admitted: number;
  chars: number;
}

export interface Rendered {
  context: string;
  chars: number;
  blocks: RenderedBlock[];
}

// ---------------------------------------------------------------------------
// Eval / search
// ---------------------------------------------------------------------------

/** One model call. Implementations MUST be deterministic-as-possible (temperature 0). */
export type ExecutorFn = (prompt: string, signal?: AbortSignal) => Promise<string>;

export interface FailureItem {
  index: number;
  text: string;
  gold: string[];
  predicted: string[];
  reasoning?: string;
}

export type BuilderRequest =
  | { kind: "init"; train: TrainingRecord[]; labels: string[] }
  | {
      kind: "mutate";
      parent: KgSpec;
      train: TrainingRecord[];
      labels: string[];
      /** F0 failures only. V_sel never reaches the builder. */
      failures: FailureItem[];
      confusionSummary: string;
      variants: number;
    }
  | {
      kind: "compress";
      parent: KgSpec;
      train: TrainingRecord[];
      labels: string[];
      /** Fractions the rendered context should shrink by, e.g. [0.1, 0.2, 0.3]. */
      ratios: number[];
    };

/** Returns raw (unnormalized) specs; the kernel normalizes and caps them. */
export type BuilderFn = (req: BuilderRequest, signal?: AbortSignal) => Promise<unknown[]>;

export interface ItemResult {
  score: number; // [0,1]; exact match for single-label, set-F1 for multi-label
  predicted: string[];
  gold: string[];
  contextChars: number;
  reasoning?: string;
  parsed: boolean;
}

export interface SearchConfig {
  seed?: number;
  /** Executor-call budget; default budgetMultiplier * |V|. */
  budget?: number;
  mode?: RetrievalMode;
  multiLabel?: boolean;
  /** Max pool size kept between generations. Default 4. */
  populationSize?: number;
  /** Parallel executor calls. Default 4. */
  concurrency?: number;
  /** Variants requested per mutation. Default 3. */
  variants?: number;
  /** Stop after this many consecutive generations without any novel candidate. Default 3. */
  maxStaleGenerations?: number;
  maxGenerations?: number;
  /** Constant overrides for ablations. */
  config?: Partial<Config>;
}

export interface SearchInputs {
  train: TrainingRecord[];
  /** Validation pool V; split once into F0 (builder-visible failures) and V_sel (ranking only). */
  val: TrainingRecord[];
  /** Closed label inventory; defaults to labels seen in train. */
  labels?: string[];
  executor: ExecutorFn;
  builder: BuilderFn;
  /** Optional pre-authored raw specs used instead of an init builder call. */
  initialSpecs?: unknown[];
  signal?: AbortSignal;
  onProgress?: (event: SearchEvent) => void;
}

export interface SearchEvent {
  type: "init" | "candidate" | "promoted" | "rejected" | "builder_error" | "done";
  message: string;
  spent: number;
  budget: number;
}

export interface SearchCandidateSummary {
  specHash: string;
  origin: string;
  vselMean: number;
  vselShrunk: number;
  meanContextChars: number;
}

export interface SearchResult {
  best: { spec: KgSpec; graph: HyperGraph; summary: SearchCandidateSummary };
  pool: SearchCandidateSummary[];
  history: SearchEvent[];
  spent: number;
  budget: number;
  folds: { f0: number; vsel: number; kappa: number };
}

export function atomicLabels(label: string | string[]): string[] {
  return Array.isArray(label) ? label : [label];
}
