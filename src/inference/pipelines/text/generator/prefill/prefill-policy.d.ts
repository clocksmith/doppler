import type { InputSpan } from './prefix-embedding.js';
import type { PrefillSchedulingPolicy } from './prefill-scheduling-policy.js';

export interface PrefillPolicyState {
  dopplerLoader?: { getRoutedExpertPolicy?(): { enabled: boolean } | null } | null;
  prefillSchedulingPolicy?: PrefillSchedulingPolicy | null;
  runtimeConfig?: { inference?: { session?: {
    prefillTokenChunkSize?: number | null;
    prefillChunkWork?: number | null;
    prefillMaxInFlightChunks?: number;
    kvcache?: { maxSeqLen?: number } | null;
  } } };
  modelConfig?: {
    sessionSettings?: { prefillTokenChunkSize?: number | null };
    executionSchedule?: { kind?: string; slidingSlotCount?: number } | null;
    slidingWindow?: number | null;
    maxSeqLen?: number;
  } | null;
  kvCache?: { layout?: string; maxSeqLen?: number; hasGPUCache?(): boolean } | null;
}

export declare function resolvePrefillMaxInFlightChunks(state: PrefillPolicyState): number;

/** The most tokens a session holds, prompt and answer together. */
export declare function resolveContextLength(state: PrefillPolicyState): number;

/** Refuses a prompt that is longer than the session holds, after what it already holds. */
export declare function assertPromptFitsContext(
  state: PrefillPolicyState & { currentSeqLen: number },
  numTokens: number
): void;

export declare function resolveEffectivePrefillTokenChunkSize(
  state: PrefillPolicyState
): number | null | undefined;

export declare function resolvePrefillTokenChunkSize(state: PrefillPolicyState, numTokens: number): number | null;

/** Tokens of the next chunk under prefillChunkWork, at the sequence's position. Null: read the rest in one piece. */
export declare function resolvePrefillWorkChunk(
  state: PrefillPolicyState & { currentSeqLen: number },
  numTokens: number,
  opts?: { embeddingOverrides?: unknown; embeddingInputSpan?: unknown; multimodalBidirectionalSpan?: unknown; _trailingLogitRows?: number }
): number | null;

export declare function releasePerLayerInputBuffer(
  buffer: GPUBuffer | null | undefined,
  recorder: { trackTemporaryBuffer(buffer: GPUBuffer): void } | null | undefined,
  decodeBuffers: { ownsBuffer(buffer: GPUBuffer): boolean } | null | undefined,
  pleCache?: { ownedBuffers?: Set<GPUBuffer> } | null
): void;

/** One _prefill call: its first position and whether its hidden output feeds a later token chunk. */
export interface PrefillCallShape {
  startPos: number;
  returnHidden: boolean;
}

/**
 * Prefill command batching is bypassed for debug, paged, multimodal-bidirectional with a GPU
 * cache, and token-chunked calls that share KV with another chunk call (startPos > 0 or a
 * non-final chunk). A prompt that fits one token chunk is one direct call and keeps batching.
 */
export declare function shouldDisablePrefillCommandBatching(
  state: PrefillPolicyState,
  opts: Record<string, unknown>,
  multimodalBidirectionalSpan: InputSpan | null,
  call: PrefillCallShape
): boolean;
