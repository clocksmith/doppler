import type { InferencePipeline, KVCacheSnapshot, PromptInput } from '../../inference/pipelines/text.js';
import type { ChatMessage } from "../../inference/pipelines/text/generator/request/chat-format.js";
import type { GenerateOptions } from '../../generation/index.js';
import type { GenerationRequestEvidence } from "../../inference/pipelines/text/generator/request/generation-request.js";
import type { RDRRManifest } from '../../formats/rdrr/index.js';
import type { LogitsStepResult, PipelineStats, PrefillResult, SequenceEncodeOptions, SequenceEncodeResult } from '../../inference/pipelines/text/types.d.ts';
import type { LoRAManifest } from '../runtime/types.js';
import type { LoRALoadOptions, DopplerPreparedLoRA } from '../runtime/lora.js';
import type { DopplerPersistentCacheReceipt } from '../runtime/model-source.js';
import type { DopplerResolutionPolicy, ResolvedDopplerResolutionPolicy } from '../runtime/resolution-policy.js';
import type {
  DopplerComparisonFingerprint,
  DopplerInspectionTokenRecord,
  DopplerObservationPolicy,
  DopplerWordQualityRecord,
} from '../inspection.js';

export type DopplerGenerateOptions = Omit<GenerateOptions, 'stopTokens'>;

export type DopplerEvidenceStats = Omit<PipelineStats, 'gpuTimePrefillMs' | 'gpuTimeDecodeMs'> & {
  gpuTimePrefillMs: number | null;
  gpuTimeDecodeMs: number | null;
};

export interface DopplerGenerationConfigEvidence extends GenerationRequestEvidence {
  logitMaskIdentity?: { id: string; contentDigest: string };
}

export interface DopplerGenerationBackendIdentity {
  backend: 'webgpu';
  adapter: {
    vendor: string | null;
    architecture: string | null;
    device: string | null;
    description: string | null;
  };
  hasF16: boolean;
  hasSubgroups: boolean;
  maxBufferSize: number;
  deviceEpoch: number;
  kernelPathId: string | null;
  kernelPathSource: string | null;
  executionPlanId: string | null;
  activationDtype: string | null;
  /** Ids of platform profiles kernel selection ran without. Absent when every profile was read. */
  platformLoadFailures?: string[];
}

export interface DopplerResolutionIdentity {
  schema: 'doppler.resolution-identity/v1';
  logicalModelId: string;
  resolvedArtifactVariantId: `sha256:${string}`;
  resolvedExecutionId: `sha256:${string}`;
}

export interface DopplerResolvedExecutionIdentity {
  schema: 'doppler.resolved-execution-identity/v1';
  runtime: {
    package: 'dopplerx';
    version: string;
    surface: 'node' | 'browser';
  };
  resolvedRuntimeSessionId: `sha256:${string}`;
  activeAdapter: string | null;
  activeAdapterId: string | null;
  activeAdapterDigest: `sha256:${string}` | null;
  backendIdentity: DopplerGenerationBackendIdentity;
}

export interface DopplerGenerationEvidence {
  /** Manifest fields from the same artifact digest used to resolve execution. */
  loadedArtifact?: NonNullable<import('../../inference/pipelines/text/state.js').PipelineState['revocationIdentity']>;
  schema: 'doppler_generation_evidence/v1';
  outputText: string;
  tokenIds: number[];
  transcript: {
    schema: 'doppler_generation_transcript/v1';
    outputText: string;
    tokenIds: number[];
  };
  transcriptHash: string;
  generationConfig: DopplerGenerationConfigEvidence;
  generationConfigHash: string;
  resolution: DopplerResolutionIdentity;
  executionIdentity: DopplerResolvedExecutionIdentity;
  runtimeProfile: {
    schema: 'doppler_runtime_profile/v1';
    runtime: {
      package: 'dopplerx';
      version: string;
      surface: 'node' | 'browser';
    };
    model: {
      modelId: string | null;
      manifestHash: string | null;
      activeAdapter: string | null;
      activeAdapterId: string | null;
      activeAdapterDigest: `sha256:${string}` | null;
    };
    resolvedRuntimeSessionId: `sha256:${string}`;
    backendIdentity: DopplerGenerationBackendIdentity;
  };
  runtimeProfileHash: string;
  backendIdentity: DopplerGenerationBackendIdentity;
  backendIdentityHash: string;
  stats: DopplerEvidenceStats | null;
}

export interface DopplerEmbeddingEvidence {
  schema: 'doppler_embedding_evidence/v1';
  embedding: Float32Array;
  tokens: number[];
  seqLen: number;
  embeddingMode: string;
  phase?: unknown;
  inputHash: `sha256:${string}`;
  outputHash: `sha256:${string}`;
  resolution: DopplerResolutionIdentity;
  executionIdentity: DopplerResolvedExecutionIdentity;
  backendIdentity: DopplerGenerationBackendIdentity;
  backendIdentityHash: `sha256:${string}`;
  stats: DopplerEvidenceStats | null;
}

export interface DopplerRerankScore {
  tokenIds: number[] | null;
  index: number;
  document: string;
  score: number;
  probability: number;
  trueLogit: number;
  falseLogit: number;
  tokenCount: number;
  scoringPath: string;
}

export interface DopplerRerankEvidence {
  schema: 'doppler_rerank_evidence/v1';
  query: string;
  documents: string[];
  scores: DopplerRerankScore[];
  ranking: Array<DopplerRerankScore & { rank: number }>;
  inputHash: `sha256:${string}`;
  outputHash: `sha256:${string}`;
  resolution: DopplerResolutionIdentity;
  executionIdentity: DopplerResolvedExecutionIdentity;
  backendIdentity: DopplerGenerationBackendIdentity;
  backendIdentityHash: `sha256:${string}`;
  stats: DopplerEvidenceStats | null;
}

export interface DopplerChatResponse {
  content: string;
  usage: {
    promptTokens: number;
    completionTokens: number;
    totalTokens: number;
  };
  evidence: DopplerGenerationEvidence;
}

export interface DopplerModelHandle {
  readonly supportsGenerationContext: boolean;
  /** Current KV allocation. Recurrent state and token history can require additional bytes. */
  readonly generationContextMinimumBytes: number | null;
  createGenerationContext(options: { maxBytes: number }): import("../../inference/pipelines/text/generator/session/sequence-state.js").GenerationContext;
  scoreChoices(request: import('../../config/choice-scoring.js').ChoiceScoringRequest,
    control?: { signal?: AbortSignal }): Promise<import('../../config/choice-scoring.js').ChoiceScoringResult>;
  /** Teacher-forced natural-log probability of an exact target continuation; see docs/api/target-sequence-scoring.md. */
  scoreTargetSequence(request: import('../../config/target-sequence-scoring.js').TargetSequenceScoringRequest,
    control?: { signal?: AbortSignal }): Promise<import('../../config/target-sequence-scoring.js').TargetSequenceScoreResult>;
  generate(prompt: string, options?: DopplerGenerateOptions): AsyncGenerator<string, void, void>;
  generateText(prompt: string, options?: DopplerGenerateOptions): Promise<string>;
  generateWithEvidence(
    prompt: string | ChatMessage[],
    options?: DopplerGenerateOptions
  ): Promise<DopplerGenerationEvidence>;
  chat(messages: ChatMessage[], options?: DopplerGenerateOptions): AsyncGenerator<string, void, void>;
  chatText(messages: ChatMessage[], options?: DopplerGenerateOptions): Promise<DopplerChatResponse>;
  embed(prompt: string, options?: Record<string, unknown>): Promise<unknown>;
  embedWithEvidence(
    prompt: string,
    options?: Record<string, unknown>
  ): Promise<DopplerEmbeddingEvidence>;
  embedBatch(prompts: string[], options?: Record<string, unknown>): Promise<unknown>;
  rerankWithEvidence(
    query: string,
    documents: string[],
    options?: { benchmark?: boolean }
  ): Promise<DopplerRerankEvidence>;
  encodeSequence(sequence: string, options?: SequenceEncodeOptions): Promise<SequenceEncodeResult>;
  resetGenerationState(): void;
  /** Exclusive with execution and resets; closing prevents late activation. */
  loadLoRA(adapter: LoRAManifest | RDRRManifest | string, loadOptions?: LoRALoadOptions): Promise<void>;
  prepareLoRA(adapter: LoRAManifest | RDRRManifest | string, loadOptions?: LoRALoadOptions): Promise<DopplerPreparedLoRA>;
  /** Requires empty sequence state; does not reacquire adapter tensors or base weights. */
  activatePreparedLoRA(prepared: DopplerPreparedLoRA): Promise<void>;
  activateLoRAFromTrainingOutput(
    trainingOutput:
      | string
      | {
        adapter?: LoRAManifest | RDRRManifest | string;
        adapterManifest?: LoRAManifest | RDRRManifest;
        adapterManifestJson?: string;
        adapterManifestUrl?: string;
        adapterManifestPath?: string;
      }
      | null
      | undefined
  ): Promise<{
    activated: boolean;
    adapterName: string | null;
    source: string | null;
    reason: string | null;
  }>;
  unloadLoRA(): Promise<void>;
  /** Seal the owner immediately, drain active work, and share one cleanup outcome. */
  unload(): Promise<void>;
  readonly activeLoRAIdentity: Readonly<Record<string, unknown>> | null;
  readonly activeLoRA: string | null;
  readonly loaded: boolean;
  readonly modelId: string;
  readonly logicalModelId: string;
  readonly resolvedArtifactVariantId: `sha256:${string}` | null;
  readonly resolutionPolicy: ResolvedDopplerResolutionPolicy;
  readonly manifestHash: string | null;
  readonly persistentCache: DopplerPersistentCacheReceipt | null;
  readonly manifest: unknown;
  readonly deviceInfo: Record<string, unknown> | null;
  readonly supportsSequence: boolean;
  readonly supportsEmbedding: boolean;
  readonly supportsRerank: boolean;
  readonly supportsTranscription: boolean;
  readonly supportsVision: boolean;
  readonly inspect: {
    listPolicies(): DopplerObservationPolicy[];
    generate(
      prompt: PromptInput,
      options?: {
        policyId?: string;
        generation?: DopplerGenerateOptions;
        topKSize?: number;
        /**
         * Narrows what an activity-recording policy saves: capture kinds, layers,
         * a token range, and smaller budgets. It can only record less than the
         * policy allows; anything outside the policy fails before the run.
         */
        capture?: import('../../debug/activity-trace.js').ActivityCaptureRequest | null;
        /**
         * Exact token IDs to prefill instead of tokenizing `prompt`. Generation
         * starts from cleared attention and recurrent state, so the last ID is
         * committed and sampling continues after it. Fails if the pipeline did
         * not prefill exactly these IDs.
         */
        inputTokenIds?: number[];
        onEvent?: (event: {
          /** Generated IDs in order, including the first and stop tokens. Decode together to preserve Unicode. */
          type: 'token';
          tokenId: number;
          index: number;
          /** Present when the selected observation policy captures token probabilities. */
          token?: DopplerInspectionTokenRecord;
        } | {
          type: 'activation-frame';
          frame: import('../../debug/activation-trace.js').ActivationFrame;
          trace: import('../../debug/activation-trace.js').ActivationTraceReceipt;
        } | {
          type: 'inspection-complete';
          receipt: DopplerModelInspectionReceipt;
        }) => void;
      }
    ): Promise<DopplerModelInspectionReceipt>;
    /**
     * Projects hidden-state vectors (for example recorded `layer-output` frames)
     * through this model's final normalization and output head, and returns the
     * `topK` candidates per vector. The result is a projection, sometimes called
     * a logit lens: an estimate of what each vector leans toward, not a token the
     * model produced at that layer. Fails for hyper-connection models and for
     * paired-precision execution plans. Does not change sequence state.
     */
    projectLayerOutputs(request: {
      vectors: Float32Array[];
      topK: number;
    }): Promise<import('../inspection.js').DopplerLayerProjection>;
  };
  readonly advanced: {
  tokenizeText(text: string): number[];
  tokenizePrompt(prompt: unknown, options?: { useChatTemplate?: boolean; thinking?: boolean }): number[];
    /** Stateful visible-output decoder; optional raw usage includes hidden reasoning. */
    createIncrementalDecoder(): import('../../inference/tokenizers/bundled/incremental-decoder.js').IncrementalTokenDecoder;
    createRawIncrementalDecoder(): import('../../inference/tokenizers/bundled/incremental-decoder.js').IncrementalTokenDecoder;
    getGenerationGeometry(): Readonly<{ vocabSize: number; maxSeqLen: number }>;
    /** Decodes a possibly incomplete generated prefix under the model output contract. */
    decodeTokenIds(tokenIds: number[]): string;
    getSpecialTokens(): Record<string, number | undefined>;
    getStopTokenIds(): number[];
    getStats(): Record<string, unknown> | null;
    /** Detached loader counters; sample outside request clocks. Throws when closed or unsupported. */
    getExpertLoadingStats(): import('../../inference/pipelines/text/expert-loading-stats.js').ExpertLoadingStats;
    getResolvedRuntimeSession(): Readonly<Record<string, unknown>>;
    prefillKV(prompt: string, options?: DopplerGenerateOptions): Promise<KVCacheSnapshot>;
    resetToSeqLen(seqLen: number): void;
    prefillWithLogits(
      prompt: string | ChatMessage[] | { messages: ChatMessage[] },
      options?: DopplerGenerateOptions
    ): Promise<PrefillResult>;
    prefillWithTokenLogits(
      prompt: PromptInput,
      tokenIds: readonly number[],
      options?: DopplerGenerateOptions
    ): Promise<{
      seqLen: number;
      tokens: number[];
      tokenIds: number[];
      logits: Float32Array;
      logitsByTokenId: Record<number, number>;
      phase?: Record<string, unknown> | null;
    }>;
    prefillWithTokenLogitsFromKV(
      prefix: KVCacheSnapshot,
      prompt: PromptInput,
      tokenIds: readonly number[],
      options?: DopplerGenerateOptions
    ): Promise<{
      seqLen: number;
      prefixTokens: number[];
      tokens: number[];
      tokenIds: number[];
      logits: Float32Array;
      logitsByTokenId: Record<number, number>;
      phase?: Record<string, unknown> | null;
    }>;
    decodeStepLogits(currentIds: number[], options?: DopplerGenerateOptions): Promise<LogitsStepResult>;
    prefillWithToken(prompt: string, options: DopplerGenerateOptions, tokenContract: { padTokenId: number | null }): Promise<import("../../inference/pipelines/text/generator/sampling/token-selection.js").SelectedTokenResult>;
    decodeStepWithToken(currentIds: number[], options: DopplerGenerateOptions, tokenContract: { padTokenId: number | null }): Promise<import("../../inference/pipelines/text/generator/sampling/token-selection.js").SelectedTokenResult>;
    generateWithPrefixKV(
      prefix: KVCacheSnapshot,
      prompt: string,
      options?: DopplerGenerateOptions
    ): AsyncGenerator<string, void, void>;
  };
}

export interface DopplerModelInspectionReceipt {
  activationTrace?: import('../../debug/activation-trace.js').ActivationTraceReceipt;
  schema: 'doppler.model-inspection-receipt/v1';
  policy: DopplerObservationPolicy;
  fingerprint: DopplerComparisonFingerprint;
  outputText: string;
  /** Exact IDs prefilled before the first generated token; null when the pipeline does not report them. */
  inputTokenIds: number[] | null;
  generatedTokenIds: number[];
  wallTimingMs: number;
  performanceRepresentative: boolean;
  tokens: DopplerInspectionTokenRecord[];
  quality: null | {
    wordSegmentation: 'doppler.word-segmentation/unicode-whitespace-v1';
    aggregation: 'doppler.perplexity/summed-word-surprisal-v1';
    rollingWindow: { unit: 'words' | 'tokens'; size: number };
    words: DopplerWordQualityRecord[];
  };
  generationEvidence: DopplerGenerationEvidence;
}

export declare function assertSupportedGenerationOptions(options?: Record<string, unknown>): void;

export declare function createModelHandle(
  pipeline: InferencePipeline,
  resolved: {
    logicalModelId?: string;
    modelId: string;
    manifestHash?: string | null;
    persistentCache?: DopplerPersistentCacheReceipt | null;
    resolutionPolicy?: DopplerResolutionPolicy | ResolvedDopplerResolutionPolicy | null;
  }
): DopplerModelHandle;
