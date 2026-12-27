export type PrefillChunkSubmitMode = 'sync' | 'async';
export type PrefillYieldMode = 'none' | 'macrotask' | 'animation-frame';

export interface PrefillSchedulingPolicyInput {
  id: string;
  chunkLayers?: number | null;
  chunkSubmitMode?: PrefillChunkSubmitMode | null;
  maxInFlightChunks?: number | null;
  tokenChunkSize?: number | null;
  yieldBetweenChunks?: PrefillYieldMode;
}

export interface PrefillSchedulingPolicy {
  readonly id: string;
  readonly chunkLayers: number | null;
  readonly chunkSubmitMode: PrefillChunkSubmitMode | null;
  readonly maxInFlightChunks: number | null;
  readonly tokenChunkSize: number | null;
  readonly yieldBetweenChunks: PrefillYieldMode;
}

export interface ResolvedLivePrefillPolicy {
  policyId: string;
  chunkLayers: number;
  chunkSubmitMode: PrefillChunkSubmitMode;
  maxInFlightChunks: number;
  yieldBetweenChunks: PrefillYieldMode;
}

export declare const PREFILL_POLICY_THROUGHPUT: PrefillSchedulingPolicy;
export declare const PREFILL_POLICY_INTERACTIVE: PrefillSchedulingPolicy;

export declare function normalizePrefillSchedulingPolicy(
  policy: PrefillSchedulingPolicyInput | null | undefined
): PrefillSchedulingPolicy | null;

export declare function resolveLivePrefillPolicy(
  state: { prefillSchedulingPolicy?: PrefillSchedulingPolicy | null } | null | undefined,
  fallback: {
    chunkLayers: number;
    chunkSubmitMode: PrefillChunkSubmitMode;
    maxInFlightChunks: number;
  }
): ResolvedLivePrefillPolicy;

/** Layers per submission by how long the GPU took for the submissions of this prefill so far. */
export interface PrefillPace {
  /** Whether the submission of `layers` layers that ends with `layer` has no room for the next layer. */
  isFull(layer: number, layers: number): boolean;
  /** layer: the last one submitted. waitMs: from the submission until the GPU finished it. */
  record(layer: number, layers: number, waitMs: number): void;
}

/** layerTypes: the kind of each layer; null when the model has one kind. */
export declare function createPrefillPace(numTokens: number, layerTypes: readonly string[] | null): PrefillPace;

export declare function yieldPrefillBoundary(
  yieldMode: PrefillYieldMode | null | undefined,
  signal?: AbortSignal | null
): Promise<void>;

export declare function submitPrefillLayerChunk(args: {
  state: {
    prefillSchedulingPolicy?: PrefillSchedulingPolicy | null;
    stats: {
      prefillChunkCount?: number;
      prefillPolicyTransitions: Array<{
        kind: string;
        layer: number;
        fromPolicyId: string;
        toPolicyId: string;
      }>;
    };
  };
  layer: number;
  /** Layers in this submission. */
  layers: number;
  pace: PrefillPace;
  numLayers: number;
  numTokens: number;
  startPos: number;
  baseChunkLayers: number;
  fallbackSubmitMode: PrefillChunkSubmitMode;
  resolveMaxInFlight: () => number;
  lastPolicyId: string;
  currentRecorder: {
    submit(options?: { cleanup?: string }): void;
    submitAndWait(): Promise<void>;
    completeDeferredCleanup(): Promise<void>;
  };
  submittedChunks: Array<{ completeDeferredCleanup(): Promise<void> }>;
  settleSubmittedChunks: () => Promise<void>;
  recordRecorderStats: (state: unknown, recorder: unknown) => void;
  recordProfile: (recorder: unknown) => Promise<void>;
  opts: {
    profile?: boolean;
    signal?: AbortSignal | null;
    onPrefillChunkBoundary?: (event: Record<string, unknown>) => void | Promise<void>;
  };
}): Promise<{ policyId: string; chunkSubmitWaitMs: number }>;
