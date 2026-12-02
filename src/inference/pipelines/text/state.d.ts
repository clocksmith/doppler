/**
 * Pipeline State
 *
 * Holds the state of the inference pipeline:
 * - Model configuration and weights
 * - Runtime state (tokenizer, KV cache, etc.)
 * - Statistics
 *
 * @module inference/pipelines/text/state
 */

import { Tokenizer } from '../../tokenizer.js';
import { KVCache } from '../../kv-cache/base.js';
import { SlidingWindowKVCache } from '../../kv-cache/sliding-window.js';
import { TieredKVCache } from '../../kv-cache/tiered.js';
import { BasisDecomposedPagedCache } from '../../kv-cache/basis-decomposed-paged.js';
import { MixedGeometryKVCache } from '../../kv-cache/mixed-geometry.js';
import { MoERouter } from '../../moe-router.js';
import { SpeculativeDecoder } from '../../speculative.js';
import { DecodeBufferManager } from '../../decode-buffers.js';
import { DecodeRing } from '../../decode-ring.js';
import type { Manifest, ParsedModelConfig } from './config.js';
import type { LayerWeights, ExpertWeights, RouterWeights, PipelineStats, BatchingStats } from './types.js';
import type { WeightBuffer, CpuWeightBuffer } from '../../../gpu/weight-buffer.js';
import type { DopplerLoader } from '../../../loader/doppler-loader.js';
import type { LoadedEmbeddingPostprocessor } from '../../../loader/final-weights-loader.js';
import type { CompiledLayerPipeline } from "./execution/layer-plan.js";
import type { ExecutionPlanState } from "./execution/execution-plan.js";
import type { ExecutionV1CompiledState } from "./execution/execution-v1.js";
import type { LoRAAdapter } from './lora.js';
import type { RuntimeConfigSchema, KernelPathSchema } from '../../../config/schema/index.js';
import type { WeightDebugFlags } from "./loading/weights.js";
import type { LogitsDebugFlags } from './logits/index.js';
import type { KernelPathSource } from '../../../config/kernel-path-loader.js';
import type { EmulationContext, PipelineStorageContext } from './init.js';
import type { LinearAttentionRuntime } from "./linear-attention/linear-attention.js";
import type { PerLayerInputWeights } from '../../../loader/loader-types.js';
import type { CommandContext } from '../../../tooling/command-context.js';
import type { ObservationContext } from '../../observation-context.js';
import type { ResolvedRuntimeSession } from "./configuration/resolved-runtime-session.js";
import type { PrefillSchedulingPolicy } from "./generator/prefill/prefill-scheduling-policy.js";

export class PipelineState {
  // Components
  tokenizer: Tokenizer | null;
  kvCache: KVCache | SlidingWindowKVCache | TieredKVCache | BasisDecomposedPagedCache | MixedGeometryKVCache | import('../../kv-cache/quantized.js').QuantizedKVCache | null;
  linearAttentionRuntime: LinearAttentionRuntime | null;
  convLayerStates: Map<number, Record<string, unknown>>;
  hyperConnectionSession: import('./hyper-connection/session.js').HyperConnectionSession | null;
  loopSession: import('./loop/loop-session.js').LoopSlotSession | null;
  loopSequenceCorrupted: boolean;
  moeRouter: MoERouter | null;
  speculativeDecoder: SpeculativeDecoder | null;
  decodeBuffers: DecodeBufferManager | null;
  decodeRing: DecodeRing | null;
  finitenessBuffer: GPUBuffer | null;
  sampleReadbackBuffer: GPUBuffer | null;

  // Emulation context (null when emulation is disabled)
  emulation: EmulationContext | null;

  // Debug flags (combined for both layer and logits)
  debugFlags: WeightDebugFlags & LogitsDebugFlags;
  decodeStepCount: number;
  wholeTokenProgram: {
    program: import("./generator/whole-token/whole-token-program.js").WholeTokenProgram;
    advancers: Array<{ kind: 'kv'; owner: { seqLen: number }; layerIdx: number } | { kind: 'linear'; owner: { seqLen: number } }> | null;
    /** Position of the step 1 its kept program was verified for ahead of time, if any. */
    verifiedAhead?: number | null;
  } | null;
  resolvedKernelPath: KernelPathSchema | null;
  kernelPathSource: KernelPathSource;
  executionPlanState: ExecutionPlanState | null;
  executionV1State: ExecutionV1CompiledState | null;
  resolvedRuntimeSession: ResolvedRuntimeSession | null;
  disableRecordedLogits: boolean;
  disableFusedDecode: boolean;
  prefillSchedulingPolicy: PrefillSchedulingPolicy | null;

  // Model state
  manifest: Manifest | null;
  modelConfig: ParsedModelConfig | null;
  weights: Map<string, LayerWeights | GPUBuffer | WeightBuffer | CpuWeightBuffer | Float32Array | PerLayerInputWeights | null>;
  expertWeights: Map<string, ExpertWeights>;

  // Runtime state
  isLoaded: boolean;
  isGenerating: boolean;
  currentSeqLen: number;
  currentTokenIds: number[] | null;
  runtimeConfig: RuntimeConfigSchema;
  commandContext: CommandContext | null;
  observationContext: ObservationContext | null;
  /** An open forced-prefix diagnostic session (generator/diagnostic-sequence.js). */
  diagnosticSequence: { steps: number } | null;

  // DopplerLoader instance
  dopplerLoader: DopplerLoader | null;
  ownsDopplerLoader: boolean;

  // GPU context
  gpuContext: { device?: GPUDevice } | null;
  useGPU: boolean;

  // Memory and storage contexts
  memoryContext: Record<string, unknown> | null;
  storageContext: PipelineStorageContext | null;

  // Stats
  stats: PipelineStats;
  batchingStats: BatchingStats;

  // Base URL for loading assets
  baseUrl: string | null;

  // RoPE frequency buffers (global for full_attention layers)
  ropeFreqsCos: Float32Array | GPUBuffer | null;
  ropeFrequencyLease: import("./initialization/init-rope.js").GPURoPEBuffers | null;
  ropeFreqsSin: Float32Array | GPUBuffer | null;
  // Local RoPE frequencies for sliding_attention layers (Gemma 3: 10K theta vs 1M global)
  ropeLocalCos: Float32Array | GPUBuffer | null;
  ropeLocalSin: Float32Array | GPUBuffer | null;

  // Debug
  debug: boolean;
  // Optional layer pipeline plan (JSON-configured)
  layerPipelinePlan: CompiledLayerPipeline | null;

  // Tied embeddings
  useTiedEmbeddings: boolean;
  embeddingVocabSize: number | null;
  embeddingTranspose: boolean;
  embeddingPostprocessor: LoadedEmbeddingPostprocessor | null;

  // MoE router weights per layer
  layerRouterWeights: Map<number, RouterWeights> | null;

  // LoRA adapter (optional)
  lora: LoRAAdapter | null;
  channelGainRequest: import("./generator/activation/channel-gain.js").ChannelGainRequest | null;
  revocationIdentity: {
    logicalModelId?: string | null;
    modelId?: string | null;
    sourceCheckpointId?: string | null;
    weightCapsuleId?: string | null;
    manifestVariantId?: string | null;
    artifactVariantId?: string | null;
  } | null;

  constructor();
}
