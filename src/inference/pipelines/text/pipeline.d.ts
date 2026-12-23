/**
 * text.d.ts - Main Text Inference Pipeline (Thin Orchestrator)
 *
 * This module orchestrates inference by delegating to specialized modules:
 * - state.js: Holds model configuration, weights, and runtime state
 * - generator.js: Handles token generation loops and decoding
 * - init.js: Initialization, weight loading, KV cache, RoPE
 *
 * The pipeline maintains state and coordinates the flow from input tokens to generated output.
 *
 * @module inference/pipelines/text
 */

import { PipelineState } from './state.js';
import { PipelineGenerator } from "./generator/generator.js";
import type { Manifest } from './config.js';
import type { WeightLoadResult, PipelineContexts } from './init.js';
import type { GenerateOptions, KVCacheSnapshot, LogitsStepResult, PrefillResult, PrefillEmbeddingResult, SequenceEncodeOptions, SequenceEncodeResult, AdvanceEmbeddingResult, LayerWeights, ExpertWeights, RouterWeights, GenerationResult, PipelineStats, BatchingStats, WorkloadPhaseTiming, NativeLoRAPrefillOptions, NativeLoRAPrefillResult } from './types.js';
import type { ChatMessage } from "./generator/request/chat-format.js";
import type { LoRAAdapter } from './lora.js';
import { getBufferPool as getGlobalBufferPool } from '../../../memory/buffer-pool.js';
import type { EmulationStats } from '../../../config/schema/index.js';
import type {
  DiffusionGemmaCanvasLogitsInput,
  DiffusionGemmaCanvasStepInput,
  DiffusionGemmaCanvasStepResult,
} from "./generator/generator.js";

export {
  PREFILL_POLICY_THROUGHPUT,
  PREFILL_POLICY_INTERACTIVE,
  normalizePrefillSchedulingPolicy,
} from './generator/prefill/prefill-scheduling-policy.js';

// Re-export types for external use
export type { GenerateOptions, KVCacheSnapshot, LogitsStepResult, PrefillResult, PrefillEmbeddingResult, SequenceEncodeOptions, SequenceEncodeResult, AdvanceEmbeddingResult, LayerWeights, ExpertWeights, RouterWeights, GenerationResult, PipelineStats, BatchingStats, NativeLoRAPrefillOptions, NativeLoRAPrefillResult };
export type { PipelineContexts };

export interface ChatRequestInput {
  messages: ChatMessage[];
}

export type PromptInput = string | ChatMessage[] | ChatRequestInput;

export declare function buildConservativeMultimodalGenerationOptions(
  options?: GenerateOptions
): GenerateOptions;

export declare class AbortError extends Error {
  code: 'ABORT_ERR';
  constructor(message?: string);
}

export declare function isAbortError(err: unknown): boolean;

// ============================================================================
// Main Inference Pipeline Class
// ============================================================================

export declare class InferencePipeline extends PipelineState {
  readonly supportsGenerationContext: boolean;
  createGenerationContext(options: { maxBytes: number }): import("./generator/session/sequence-state.js").GenerationContext;
  private generator;

  // Progress callback
  private _onProgress;
  private _preloadedWeights;

  constructor();

  // ==========================================================================
  // Initialization
  // ==========================================================================

  initialize(contexts?: PipelineContexts): Promise<void>;

  loadModel(manifest: Manifest, options?: { signal?: AbortSignal }): Promise<void>;

  private _loadWeights(options?: { signal?: AbortSignal }): Promise<void>;
  private _ensureVisionWeightsLoaded(): Promise<void>;
  private _ensureAudioWeightsLoaded(): Promise<void>;

  setPreloadedWeights(weights: WeightLoadResult): void;

  private _initRoPE(): Promise<void>;

  private _resolveLayerPipeline(): void;

  // ==========================================================================
  // Generation Delegates
  // ==========================================================================

  generate(prompt: PromptInput, options?: GenerateOptions): AsyncGenerator<string, void, void>;
  generateTokens(prompt: PromptInput, options?: GenerateOptions): AsyncGenerator<number, void, void>;
  generateTokenIds(
    prompt: PromptInput,
    options?: GenerateOptions
  ): Promise<{ tokenIds: number[]; inputTokenIds: number[]; stats: PipelineStats }>;

  resetToSeqLen(seqLen: number): void;
  resetGenerationState(): void;
  getPrefillSchedulingPolicy(): import('./generator/prefill/prefill-scheduling-policy.js').PrefillSchedulingPolicy | null;
  setPrefillSchedulingPolicy(
    policy: import('./generator/prefill/prefill-scheduling-policy.js').PrefillSchedulingPolicyInput | null
  ): {
    previousPolicy: import('./generator/prefill/prefill-scheduling-policy.js').PrefillSchedulingPolicy | null;
    policy: import('./generator/prefill/prefill-scheduling-policy.js').PrefillSchedulingPolicy | null;
    appliedAtBoundary: 'next-completed-chunk';
  };
  resetPrefillSchedulingPolicy(): {
    previousPolicy: import('./generator/prefill/prefill-scheduling-policy.js').PrefillSchedulingPolicy | null;
    policy: import('./generator/prefill/prefill-scheduling-policy.js').PrefillSchedulingPolicy | null;
    appliedAtBoundary: 'next-completed-chunk';
  };

  decodeStepLogits(currentIds: number[], options?: GenerateOptions): Promise<LogitsStepResult>;
  prefillWithToken(prompt: PromptInput, options: GenerateOptions, tokenContract: { padTokenId: number | null }): Promise<import("./generator/sampling/token-selection.js").SelectedTokenResult>;
  decodeStepWithToken(currentIds: number[], options: GenerateOptions, tokenContract: { padTokenId: number | null }): Promise<import("./generator/sampling/token-selection.js").SelectedTokenResult>;

  advanceWithToken(tokenId: number, options?: GenerateOptions): Promise<void>;

  advanceWithTokenAndEmbedding(tokenId: number, options?: GenerateOptions): Promise<AdvanceEmbeddingResult>;

  prefillKVOnly(prompt: PromptInput, options?: GenerateOptions): Promise<KVCacheSnapshot>;

  prefillForLoRATraining(
    inputIds: readonly number[] | Int32Array | Uint32Array,
    options: NativeLoRAPrefillOptions
  ): Promise<NativeLoRAPrefillResult>;

  computeDiffusionGemmaCanvasLogits(
    args: DiffusionGemmaCanvasLogitsInput,
    options?: GenerateOptions & { __internalGenerate?: boolean }
  ): Promise<Float32Array>;

  /**
   * Applies the final normalization and output head to caller-supplied hidden
   * states (`rowCount` rows of `hiddenSize`). An observation aid: the logits
   * are a projection, not what the model produced at an earlier layer. Does
   * not read or change sequence state.
   */
  projectHiddenStates(hiddenStates: Float32Array, rowCount: number): Promise<import("./logits/hidden-projection.js").HiddenProjectionResult>;

  computeDiffusionGemmaCanvasStep(
    args: DiffusionGemmaCanvasStepInput,
    options?: GenerateOptions & { __internalGenerate?: boolean }
  ): Promise<DiffusionGemmaCanvasStepResult>;

  prefillWithEmbedding(prompt: PromptInput, options?: GenerateOptions): Promise<PrefillEmbeddingResult>;

  embed(prompt: string, options?: GenerateOptions): Promise<{
    embedding: Float32Array;
    tokens: number[];
    seqLen: number;
    embeddingMode: string;
    phase?: WorkloadPhaseTiming | null;
  }>;

  embedBatch(prompts: string[], options?: GenerateOptions): Promise<Array<{
    embedding: Float32Array;
    tokens: number[];
    seqLen: number;
    embeddingMode: string;
  }>>;

  encodeSequence(sequence: string, options?: SequenceEncodeOptions): Promise<SequenceEncodeResult>;

  prefillWithLogits(prompt: PromptInput, options?: GenerateOptions): Promise<PrefillResult>;
  /**
   * Open one operator-diagnostics session for a forced-prefix sequence: the following
   * prefillWithLogits and decodeStepLogits calls record into it, each labelled with its
   * phase, absolute position (decode) and sequence step.
   */
  beginDiagnosticSequence(options?: { captureConfig?: Partial<import('../../../debug/capture-policy.js').CaptureConfig> }): void;
  /** Close the open diagnostic sequence and return its timeline. */
  endDiagnosticSequence(): import("./generator/session/diagnostic-sequence.js").DiagnosticSequenceResult;

  prefillWithTokenLogits(prompt: PromptInput, tokenIds: readonly number[], options?: GenerateOptions): Promise<{
    seqLen: number;
    tokens: number[];
    tokenIds: number[];
    logits: Float32Array;
    logitsByTokenId: Record<number, number>;
    phase?: WorkloadPhaseTiming | null;
  }>;

  /**
   * Teacher-forced target scoring: natural-log probability of each `targetTokenIds[i]` given
   * `options.inputIds` plus the earlier target tokens, from one prefill whose LM head projects
   * only the trailing target-predicting rows. Leaves the KV cache advanced; callers reset.
   */
  prefillWithTargetTokenLogProbs(prompt: PromptInput, targetTokenIds: readonly number[], options: GenerateOptions & { inputIds: number[] }): Promise<import("./generator/adapters/target-scoring.js").TargetTokenLogProbsResult>;

  prefillWithTokenLogitsFromKV(prefix: KVCacheSnapshot, prompt: PromptInput, tokenIds: readonly number[], options?: GenerateOptions): Promise<{
    seqLen: number;
    prefixTokens: number[];
    tokens: number[];
    tokenIds: number[];
    logits: Float32Array;
    logitsByTokenId: Record<number, number>;
    phase?: WorkloadPhaseTiming | null;
  }>;

  applyKVCacheSnapshot(snapshot: KVCacheSnapshot): void;

  generateWithPrefixKV(
    prefix: KVCacheSnapshot,
    prompt: PromptInput,
    options?: GenerateOptions
  ): AsyncGenerator<string, void, void>;

  // ==========================================================================
  // Utility Methods
  // ==========================================================================

  /** Explicit CPU-only loader counters; not GPU timing or an automatic generation capture. */
  getExpertLoadingStats(): import('./expert-loading-stats.js').ExpertLoadingStats;
  getStats(): PipelineStats;

  getBatchingStats(): BatchingStats;

  getMemoryStats(): {
    used: number;
    pool?: import('../../../memory/buffer-pool.js').PoolStats;
    kvCache?: {
      allocated?: number;
      used?: number;
      seqLen?: number;
      maxSeqLen?: number;
      layout?: string | null;
      kvDtype?: string | null;
      counters?: Record<string, unknown> | null;
    };
    /** Session-owned storage, including cumulative prepared binding counters. */
    decodeBuffers?: NonNullable<ReturnType<import('../../decode-buffers.js').DecodeBufferManager['getStats']>>;
    emulation?: EmulationStats;
  };

  getKVCacheStats(): { seqLen: number; maxSeqLen: number } | null;

  getBufferPool(): ReturnType<typeof getGlobalBufferPool> | null;

  unload(): Promise<void>;

  /** Rejects changes during generation or after unloading; retains revocation checks. */
  setLoRAAdapter(adapter: LoRAAdapter | null): void;

  getActiveLoRA(): LoRAAdapter | null;

  replayChannelRotation(capture: import("./generator/activation/channel-gain.js").ChannelGainRequest, spec: import("./generator/activation/channel-gain.js").ChannelGainSpec): Promise<Float32Array>;
  beginChannelRotationRequest(spec: import("./generator/activation/channel-gain.js").ChannelGainSpec): import("./generator/activation/channel-gain.js").ChannelGainRequest;
  beginChannelGainRequest(spec: import("./generator/activation/channel-gain.js").ChannelGainSpec): import("./generator/activation/channel-gain.js").ChannelGainRequest;
  reset(): void;

  releaseGPUResources(): void;
}

// ============================================================================
// Factory Function
// ============================================================================

export declare class EmbeddingPipeline extends InferencePipeline {
  generate(prompt: PromptInput, options?: GenerateOptions): AsyncGenerator<string, void, void>;
}

export { InferencePipeline as Pipeline };
