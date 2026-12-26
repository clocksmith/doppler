import type { ChatMessage } from "../../inference/pipelines/text/generator/request/chat-format.js";
import type { GenerationCompletion } from '../../config/generation-contract.js';
import type { SequenceEncodeOptions, SequenceEncodeResult } from '../../inference/pipelines/text/types.d.ts';
import type {
  DopplerGenerateOptions,
  DopplerGenerationEvidence,
  DopplerEmbeddingEvidence,
  DopplerModelHandle,
  DopplerModelInspectionReceipt,
} from '../model-host/model-session.js';
import type { DopplerPersistentCacheReceipt } from './model-source.js';
import type { ResolvedDopplerResolutionPolicy } from './resolution-policy.js';

export type DopplerPromptInput = string | ChatMessage[] | { messages: ChatMessage[] };
export type DopplerCapability =
  | 'generate'
  | 'stream'
  | 'thinking'
  | 'embed'
  | 'sequence'
  | 'targetScoring'
  | 'inspect'
  | 'generationContext'
  | 'lora'
  | 'advanced';
export type DopplerObservationTier = 'always' | 'guided-quality' | 'deep-xray';
export type DopplerObservationPolicyId =
  | 'demo/always-on'
  | 'demo/guided-quality'
  | 'demo/deep-xray';

export interface DopplerScopedGenerateOptions extends DopplerGenerateOptions {
  observe?: DopplerObservationTier | DopplerObservationPolicyId;
  observationPolicy?: DopplerObservationTier | DopplerObservationPolicyId;
}

export interface DopplerGenerationResult {
  schema: 'doppler.generation-result/v1';
  outputText: string;
  content: string;
  tokenIds: number[];
  /** Null when an older handle supplies no authoritative stopping metadata. */
  completion: GenerationCompletion | null;
  /** Present when the runtime applied an explicit thinking setting to this generation. */
  thinkingApplied?: boolean;
  resolution: DopplerGenerationEvidence['resolution'];
  usage: {
    promptTokens: number | null;
    completionTokens: number;
    totalTokens: number | null;
  };
  observation: {
    policyId: DopplerObservationPolicyId;
    tier: DopplerObservationTier;
    executionClassification: 'representative' | 'observed' | 'deep-diagnostic';
    executionChanged: boolean;
    unavailable: string[];
    deepEvidenceAvailable: boolean | null;
  };
  fingerprint: {
    logicalModelId: string | null;
    resolvedArtifactVariantId: `sha256:${string}` | null;
    resolvedExecutionId: `sha256:${string}` | null;
    modelId: string | null;
    manifestHash: string | null;
    tokenizerHash: string | null;
    executionPlanId: string | null;
    kernelPathId: string | null;
    runtimeProfileHash: string | null;
    backendIdentityHash: string | null;
    observationPolicyId: DopplerObservationPolicyId;
  };
  inspectionReceipt: DopplerModelInspectionReceipt | null;
  evidence: DopplerGenerationEvidence;
}

export type DopplerGenerationPhase = import('../../inference/generation-output.js').GenerationPhase;

export type DopplerGenerationEvent =
  | {
    schema: 'doppler.generation-event/v1';
    type: 'phase';
    phase: DopplerGenerationPhase;
    observationPolicyId: DopplerObservationPolicyId;
  }
  | {
    schema: 'doppler.generation-event/v1';
    type: 'text-delta';
    text: string;
    observationPolicyId: DopplerObservationPolicyId;
  }
  | {
    schema: 'doppler.generation-event/v1';
    /** Text the model wrote inside a thinking block. It is never part of `text-delta` or `outputText`. */
    type: 'thinking-delta';
    text: string;
    observationPolicyId: DopplerObservationPolicyId;
  }
  | {
    schema: 'doppler.generation-event/v1';
    type: 'complete';
    outputText: string;
    /** Present when the model emitted thinking text during the stream. */
    thinkingText?: string;
    /** Present when the runtime applied an explicit thinking setting to this stream. */
    thinkingApplied?: boolean;
    /** Counts raw generated tokens, including tokens hidden from visible output. */
    completion: GenerationCompletion | null;
    observationPolicyId: DopplerObservationPolicyId;
  };

export interface DopplerScopedModelSession {
  readonly schema: 'doppler.scoped-session/v1';
  readonly capabilities: Readonly<Record<DopplerCapability, boolean>>;
  readonly closed: boolean;
  readonly loaded: boolean;
  readonly modelId: string;
  readonly logicalModelId: string;
  readonly resolvedArtifactVariantId: `sha256:${string}` | null;
  readonly resolutionPolicy: ResolvedDopplerResolutionPolicy;
  readonly manifestHash: string | null;
  readonly persistentCache: DopplerPersistentCacheReceipt | null;
  readonly manifest: unknown;
  readonly activeLoRA: string | null;
  readonly deviceInfo: Record<string, unknown> | null;
  readonly advanced: DopplerModelHandle['advanced'];
  supports(capability: DopplerCapability): boolean;
  require(capability: DopplerCapability): true;
  createGenerationContext(options: { maxBytes: number }): import("../../inference/pipelines/text/generator/session/sequence-state.js").GenerationContext;
  generate(input: DopplerPromptInput, options?: DopplerScopedGenerateOptions): Promise<DopplerGenerationResult>;
  stream(input: DopplerPromptInput, options?: DopplerScopedGenerateOptions): AsyncGenerator<DopplerGenerationEvent, void, void>;
  inspect(
    input: string,
    options?: DopplerScopedGenerateOptions & {
      topKSize?: number;
      onEvent?: (event: { type: 'inspection-complete'; receipt: DopplerModelInspectionReceipt }) => void;
    }
  ): Promise<DopplerModelInspectionReceipt>;
  embed(input: string, options?: Record<string, unknown>): Promise<DopplerEmbeddingEvidence>;
  encodeSequence(sequence: string, options?: SequenceEncodeOptions): Promise<SequenceEncodeResult>;
  /** Requires `supports('targetScoring')`; serialized with generation on the loaded pipeline. */
  scoreTargetSequence(
    request: import('../../config/target-sequence-scoring.js').TargetSequenceScoringRequest,
    options?: { signal?: AbortSignal }
  ): Promise<import('../../config/target-sequence-scoring.js').TargetSequenceScoreResult>;
  loadLoRA(adapter: unknown, options?: Record<string, unknown>): Promise<void>;
  prepareLoRA(adapter: unknown, options?: Record<string, unknown>): Promise<import('./lora.js').DopplerPreparedLoRA>;
  activatePreparedLoRA(prepared: import('./lora.js').DopplerPreparedLoRA): Promise<void>;
  unloadLoRA(): Promise<void>;
  resetGenerationState(): void;
  /** Blocks new work immediately; all calls await one unload and retain its failure. */
  close(): Promise<void>;
}

export declare const OBSERVATION_POLICIES: Readonly<Record<
  DopplerObservationTier,
  {
    id: DopplerObservationPolicyId;
    tier: DopplerObservationTier;
    executionClassification: 'representative' | 'observed' | 'deep-diagnostic';
  }
>>;

export declare function createScopedModelSession(handle: DopplerModelHandle): DopplerScopedModelSession;
