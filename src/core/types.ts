import type { UndirectedGraph } from "graphology";
import type { SerializedGraph } from "graphology-types";

export const DEFAULTS = {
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
  recencyHalfLife: 30,

  // Section 3.4 & C.5: Search & executor constants
  minibatchSize: 10,
  maxFoldSize: 25,
  crossoverProb: 0.6,
  /** Variants requested per mutate turn (compress is fixed at 3). Fewer cuts builder output tokens; the paper uses 3. */
  variantsPerMutate: 3,
  shrinkagePseudoCount: 8,
  maxFailurePackItems: 40,
  maxConfusionPairs: 20,
  budgetMultiplier: 9,
  seedBuilds: 2,
  onlineRevisionInterval: 10,
  executorTemperature: 0,
  executorMaxTokens: 16_384,
  executorTimeoutMs: 600_000,
  executorMaxRetries: 10,
} as const;

export type HarnessConfig = { -readonly [K in keyof typeof DEFAULTS]: number };
export const resolveConfig = (overrides?: Partial<HarnessConfig>): HarnessConfig => ({
  ...DEFAULTS,
  ...overrides,
});

export type LabelValue = string | string[];
export interface LabeledRecord {
  index: number;
  text: string;
  label: LabelValue;
}

export interface DistinguishRule {
  against: string;
  rule: string;
}

export interface LabelSpecBlock {
  cues: string[];
  distinguish: DistinguishRule[];
}

export interface KgSpec {
  labels: Record<string, LabelSpecBlock>;
  exemplars: number[];
  rules: string[];
}

export type NodeType = "label" | "concept" | "error_pattern" | "example" | "lesson";
export type EdgeType = "supports_label" | "confusion_cluster";
export type RetrievalMode = "hypergraph" | "flat" | "binarized";
export type RetrievalScorer = "idf-jaccard" | "bm25";

export type EntityNodeAttr = {
  kind: "entity";
  nodeType: NodeType;
  text: string;
  trainIndex?: number;
  rawText?: string;
  labels?: string[];
};

export type HyperEdgeNodeAttr = {
  kind: "hyperedge";
  edgeType: EdgeType;
  confidence: number;
  frequency: number;
  age: number;
  source: string;
  split?: string;
};

export type LeviNodeAttr = EntityNodeAttr | HyperEdgeNodeAttr;
export type LeviGraphAttr = {
  specHash: string;
  sharedPrefix: string;
  sharedSuffix: string;
};

export type LeviGraph = UndirectedGraph<LeviNodeAttr, Record<string, never>, LeviGraphAttr>;
export type SerializedHyperGraph = SerializedGraph<
  LeviNodeAttr,
  Record<string, never>,
  LeviGraphAttr
>;

export interface ScoredId {
  id: string;
  score: number;
}

export interface BoundaryCase {
  sourceLabel: string;
  alternativeLabel: string;
  ruleText: string;
  exemplarId: string | null;
  confidence: number;
}

export interface RetrievalResult {
  strippedQuery: string;
  mode: RetrievalMode;
  traversalUsed: boolean;
  confusionDensity: number;
  selectedExemplars: ScoredId[];
  traversedExemplars: ScoredId[];
  boundaryCases: BoundaryCase[];
  rankedLabelIds: ScoredId[];
  traversedHyperedgeIds: string[];
  lessonIds: string[];
}

export interface RenderedContext {
  context: string;
  charCount: number;
  playbookCharCount: number;
  admittedLabels: string[];
  admittedExemplarIndices: number[];
  admittedBoundaryLabels: string[];
  traversalUsed: boolean;
  goldLabelInContext: boolean;
}

export interface ExecutorCallOptions {
  temperature: number;
  maxTokens: number;
  timeoutMs: number;
  maxRetries: number;
  signal?: AbortSignal;
}

export type ExecutorFn = (prompt: string, options: ExecutorCallOptions) => Promise<string>;
export type ItemScorer = (predicted: string, gold: LabelValue) => number;

export interface FailureItem {
  index: number;
  text: string;
  gold: LabelValue;
  predicted: string;
  score: number;
  goldInContext: boolean;
}

export interface FailurePack {
  failures: FailureItem[];
  confusionPairs: Array<{ gold: string; predicted: string; count: number }>;
}

export type BuilderOperator = "build" | "mutate" | "compress";
/**
 * A builder that throws skips that generation and the search continues. Throw an error with
 * `fatal: true` (e.g. missing credentials) to stop the search instead, since retrying cannot help.
 */
export type BuilderFn = (req: {
  operator: BuilderOperator;
  directiveIndex?: number;
  /** mutate only: how many variant specs to write (at least 1). */
  variantCount?: number;
  parentSpec?: KgSpec;
  failurePack?: FailurePack;
  trainRecords: readonly LabeledRecord[];
  closedLabels?: readonly string[];
  /** Aborted when the search is cancelled; long-running builders should stop. */
  signal?: AbortSignal | undefined;
}) => Promise<KgSpec[]>;

export interface EvaluatedCandidate {
  specHash: string;
  spec: KgSpec;
  graph: LeviGraph;
  lineage: { operator: BuilderOperator | "crossover"; parentHashes: string[]; generation: number };
  evaluatedItemIds: Set<number>;
  fullyEvaluated: boolean;
  meanContextChars: number;
}

/** Entry counts of a spec; compared before and after normalization to see how much of a builder's output survived. */
export interface SpecStats {
  labels: number;
  cues: number;
  distinguish: number;
  exemplars: number;
  rules: number;
}

export interface CandidateDiagnostics {
  specHash: string;
  operator: BuilderOperator | "crossover";
  generation: number;
  /** Counts in the builder's raw output, before normalizeSpec. */
  raw: SpecStats;
  /** Counts after normalizeSpec (closed labels, Table C.2 caps, dedupe). */
  normalized: SpecStats;
  /** Exemplar indices that resolved against train.jsonl; normalized.exemplars - compiledExemplars were hallucinated. */
  compiledExemplars: number;
  /** confusion_cluster hyperedges per label; traversal needs >= confusionDensityThreshold. */
  confusionDensity: number;
  executorCalls: number;
  /** Calls where a final_answer was recovered. */
  parsed: number;
  /** Calls whose reply was not strict JSON and needed jsonrepair or slicing. */
  repaired: number;
  /** Scored items whose retrieval ran graph traversal instead of the flat path. */
  traversalFired: number;
  /** Mean score and item count on F0 (the fold the builder saw failures from); null when unevaluated. */
  f0: { score: number | null; items: number };
  /** Mean score and item count on the ranking fold (V_sel, or all of V when there is none). */
  vSel: { score: number | null; items: number };
}

export interface BuilderTurn {
  operator: BuilderOperator;
  ms: number;
  /** Specs the turn returned; 0 when it failed (see error). */
  returned: number;
  error?: string;
}

export interface OnlinePrediction {
  index: number;
  predicted: string;
  score: number;
  contextChars: number;
  /** A final_answer was recovered from the reply. */
  parseOk: boolean;
  /** The executor call failed after its retries; the item scores 0. */
  error?: string;
}

/** A builder revision of the online stream, taken after `afterItems` items were scored. */
export type OnlineRevision = BuilderTurn & { afterItems: number };

/** Emitted after every scored item (with `item`) and around every builder revision. */
export interface OnlineProgress {
  answered: number;
  total: number;
  /** Prequential mean over the items answered so far. */
  meanScore: number;
  message: string;
  item?: OnlinePrediction;
}

export interface OnlineResult {
  meanScore: number;
  meanContextChars: number;
  predictions: OnlinePrediction[];
  revisions: OnlineRevision[];
  /** The signal stopped the stream before its last item; the scores cover the items answered. */
  cancelled: boolean;
  finalGraph: LeviGraph;
  finalSpec: KgSpec;
}

export interface EvolutionDiagnostics {
  builder: { calls: number; proposed: number; duplicates: number; turns: BuilderTurn[] };
  /** unparsedSamples: the first few raw replies (truncated) from which no final_answer could be recovered. */
  executor: { calls: number; parsed: number; repaired: number; unparsedSamples: string[] };
  traversal: { scored: number; fired: number };
  candidates: CandidateDiagnostics[];
}

export interface EvolutionResult {
  diagnostics: EvolutionDiagnostics;
  winner: EvaluatedCandidate;
  winnerSelectionScore: number;
  winnerRawValScore: number;
  archive: EvaluatedCandidate[];
  candidatesEvaluated: number;
  spentEvaluations: number;
  budget: number;
}
