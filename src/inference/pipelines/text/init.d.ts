/**
 * Pipeline initialization - model loading, tokenizer setup, KV cache, RoPE.
 *
 * This module handles all initialization tasks for the inference pipeline:
 * - Loading model manifest and parsing configuration
 * - Initializing tokenizer
 * - Setting up KV cache (standard or sliding window)
 * - Computing RoPE frequency buffers (linear or YARN scaling)
 * - Loading model weights via DopplerLoader
 * - Setting up MoE router if applicable
 *
 * @module inference/pipelines/text/init
 */

import type { ParsedModelConfig, Manifest } from './config.js';
import type { KernelCapabilities } from '../../../gpu/device.js';
import type { WeightBuffer, CpuWeightBuffer } from '../../../gpu/weight-buffer.js';
import type { LoadedEmbeddingPostprocessor } from '../../../loader/final-weights-loader.js';
import type {
  DiffusionGemmaSelfConditioningWeights,
  LoaderLoadTiming,
  PerLayerInputWeights,
} from '../../../loader/loader-types.js';
import { KVCache } from '../../kv-cache/base.js';
import { SlidingWindowKVCache } from '../../kv-cache/sliding-window.js';
import { TieredKVCache } from '../../kv-cache/tiered.js';
import { BasisDecomposedPagedCache } from '../../kv-cache/basis-decomposed-paged.js';
import { QuantizedKVCache } from '../../kv-cache/quantized.js';
import { MixedGeometryKVCache } from '../../kv-cache/mixed-geometry.js';
import { Tokenizer, type ModelManifest as TokenizerManifest } from '../../tokenizer.js';
import { MoERouter } from '../../moe-router.js';
import { SpeculativeDecoder } from '../../speculative.js';
import type { LayerWeights, RouterWeights } from './types.js';
import type { CommandContext } from '../../../tooling/command-context.js';
import type {
  KVCacheConfigSchema,
  RuntimeConfigSchema,
  LoadingConfigSchema,
  MoERoutingConfigSchema,
  SpeculativeConfigSchema,
  KernelPathSchema,
} from '../../../config/schema/index.js';
import type { LoaderDebugConfigSchema } from "../../../config/schema/runtime/debug.schema.js";
import type { KernelPathSource } from '../../../config/kernel-path-loader.js';
import type { ExecutionV1PerLayerInputsSessionSchema } from "../../../config/schema/execution/execution-v1.schema.js";
import type { DopplerLoader } from '../../../loader/doppler-loader.js';

export interface PipelineStorageContext {
  rangeLease?: import('../../../storage/verified-piece-gather.js').VerifiedRangeLeasePort;
  preflight?: () => Promise<void>;
  startReadAhead?: () => void;
  releaseRetainedSources?: () => void;
  loadShard?: (index: number) => Promise<ArrayBuffer | Uint8Array>;
  loadShardRange?: (
    index: number,
    offset: number,
    length?: number | null
  ) => Promise<ArrayBuffer | Uint8Array>;
  loadShardRangeInto?: ((index: number, offset: number, destination: Uint8Array) => Promise<number>) | null;
  streamShardRange?: (
    index: number,
    offset?: number,
    length?: number | null,
    options?: { chunkBytes?: number }
  ) => AsyncIterable<ArrayBuffer | Uint8Array>;
  loadTokenizerJson?: () => Promise<Record<string, unknown> | string | null | undefined>;
  loadTokenizerModel?: (path?: string) => Promise<ArrayBuffer | Uint8Array | null | undefined>;
  loadAuxiliaryFile?: (path: string) => Promise<ArrayBuffer | Uint8Array | null | undefined>;
  loadTensorsJson?: () => Promise<string | Record<string, unknown> | null | undefined>;
  verifyHashes?: boolean;
  close?: () => Promise<void>;
}

export interface EmulationContext {
  config: {
    topology: { gpuCount: number };
    timingMode: string;
  };
  getStats(): unknown;
  destroy(): void | Promise<void>;
}

export function createNodeFileShardStorageContext(
  baseUrl: string | null | undefined,
  manifest: Manifest,
  options?: {
    verifyHashes?: boolean;
    verificationBufferBytes?: number;
    retainedVerifiedBytes?: number;
    retainedReadAhead?: boolean;
  }
): PipelineStorageContext | null;


/**
 * External contexts that can be injected into the pipeline.
 */
export interface PipelineContexts {
  /** Stop construction between awaited loading operations; pending work settles before cleanup. */
  signal?: AbortSignal;
  partition?: import('../../../loader/loader-types.js').LoadOptions['partition'];
  /** Immutable normalized command identity; observation-only, never numeric policy */
  commandContext?: CommandContext | null;
  /** GPU context (device, capabilities) */
  gpu?: { device?: GPUDevice; capabilities?: KernelCapabilities };
  /** Memory context for allocation */
  memory?: Record<string, unknown>;
  /** Storage context for custom shard loading */
  storage?: PipelineStorageContext;
  /** Storage context alias used by several public call sites */
  storageContext?: PipelineStorageContext;
  /** Base URL for loading model files */
  baseUrl?: string;
  /** Full runtime config (merged with defaults) */
  runtimeConfig?: Partial<RuntimeConfigSchema> | RuntimeConfigSchema;
  /** Progress callback for weight loading */
  onProgress?: (progress: { percent: number; message?: string }) => void;
  /** Optional caller-owned loader instance for isolated model residency */
  loader?: DopplerLoader;
  /** True when the pipeline should release the injected loader on unload */
  ownsLoader?: boolean;
}

/**
 * RoPE configuration.
 */
export interface RoPEConfig {
  intermediatePrecision?: 'f32' | 'two-f32';
  /** Declared schedule; absent direct callers retain explicitly configured local tables. */
  layerTypes?: string[] | null;
  headDim: number;
  localHeadDim?: number;
  rotaryDim?: number;
  ropeLocalRotaryDim?: number;
  ropeInverseFrequencies?: number[] | null;
  ropeFrequencyBaseDim?: number | null;
  ropeLocalFrequencyBaseDim?: number | null;
  maxSeqLen: number;
  /** Table extent within maxSeqLen; does not change LongRoPE scaling. */
  positionCount?: number;
  ropeTheta: number;
  ropeLocalTheta?: number | null;
  mropeInterleaved?: boolean;
  mropeSection?: number[] | null;
  partialRotaryFactor?: number | null;
  ropeLocalPartialRotaryFactor?: number | null;
  ropeScale: number;
  ropeLocalScale?: number;
  ropeScalingType?: string | null;
  ropeLocalScalingType?: string | null;
  ropeScaling?: {
    factor: number;
    beta_fast?: number;
    beta_slow?: number;
    original_max_position_embeddings?: number;
  } | null;
  ropeLocalScaling?: {
    factor: number;
    beta_fast?: number;
    beta_slow?: number;
    original_max_position_embeddings?: number;
  } | null;
}

/**
 * RoPE frequency buffers.
 * Note: All buffers in a single RoPEBuffers instance will be the same type
 * (either all GPUBuffer or all Float32Array), never mixed.
 */
export interface RoPEBuffers {
  cos: GPUBuffer | Float32Array;
  sin: GPUBuffer | Float32Array;
  localCos?: GPUBuffer | Float32Array;
  localSin?: GPUBuffer | Float32Array;
}

/**
 * Type guard to check if RoPE buffers are GPU buffers.
 */
export function isGPURoPEBuffers(buffers: RoPEBuffers): buffers is {
  cos: GPUBuffer;
  sin: GPUBuffer;
  localCos?: GPUBuffer;
  localSin?: GPUBuffer;
};

/**
 * KV cache configuration.
 */
export interface KVCacheConfig {
  numLayers: number;
  numHeads: number;
  headDim: number;
  maxSeqLen: number;
  useGPU: boolean;
  layout: 'contiguous' | 'contiguous-quantized' | 'paged' | 'tiered' | 'bdpa';
  kvDtype: 'f16' | 'f32';
  pageSize?: number;
  slidingWindow?: number;
}

/**
 * Initialize RoPE (Rotary Position Embedding) frequency buffers.
 */
export function initRoPEFrequencies(
  config: RoPEConfig,
  useGPU: boolean
): Promise<RoPEBuffers>;

/**
 * Create and configure KV cache based on model configuration.
 */
export function createKVCache(modelConfig: ParsedModelConfig, useGPU: boolean, debug: boolean,
  runtimeConfig: RuntimeConfigSchema['inference'], layerRange: readonly [number, number]): KVCache | SlidingWindowKVCache;
export function createKVCache(
  modelConfig: ParsedModelConfig,
  useGPU: boolean,
  debug?: boolean,
  runtimeConfig?: KVCacheConfigSchema | RuntimeConfigSchema['inference'],
  layerRange?: readonly [number, number] | null
): KVCache
  | SlidingWindowKVCache
  | TieredKVCache
  | BasisDecomposedPagedCache
  | QuantizedKVCache
  | MixedGeometryKVCache;

/**
 * Options for tokenizer initialization.
 */
export interface InitTokenizerOptions {
  /** Base URL for loading tokenizer files */
  baseUrl?: string;
  /** Caller-supplied tokenizer hints as fallback fields (manifest takes precedence) */
  tokenizerHints?: {
    bosToken?: string;
    eosTokens?: string[];
    padToken?: string;
    addBosToken?: boolean;
    addEosToken?: boolean;
    hfModel?: string;
    allowArchFallback?: boolean;
  };
  /** Optional direct tokenizer loaders (for source-backed runtime bundles) */
  storageContext?: PipelineStorageContext;
}

/**
 * Initialize tokenizer from manifest.
 */
export function initTokenizer(
  manifest: Manifest & TokenizerManifest,
  options?: InitTokenizerOptions
): Promise<Tokenizer>;

/**
 * Weight loading result.
 */
export interface WeightLoadResult {
  loader: DopplerLoader;
  layerWeights: Map<string, LayerWeights>;
  embeddings: GPUBuffer | WeightBuffer | CpuWeightBuffer | Float32Array | null;
  lmHead: GPUBuffer | WeightBuffer | CpuWeightBuffer | Float32Array | null;
  lmHeadBias: Float32Array | null;
  finalNorm: GPUBuffer | Float32Array | null;
  hyperConnectionMixer: import('./hyper-connection/decoder-layer.js').GatedResidualWeights | null;
  finalNormBias: Float32Array | null;
  embeddingPostprocessor: LoadedEmbeddingPostprocessor | null;
  diffusionGemmaSelfConditioning: DiffusionGemmaSelfConditioningWeights | null;
  perLayerInputWeights: PerLayerInputWeights | null;
  layerRouterWeights: Map<number, RouterWeights>;
  loadTiming: LoaderLoadTiming | null;
}

export interface ResolvedWeightLoadingConfig {
  useFusedQ4K: boolean;
  q4kLayout: 'row' | 'col' | null;
  keepF32Weights: boolean;
  keepBF16Weights: boolean;
  q4kMaterializationMode: 'dense' | 'fused' | 'mixed';
  q4kFusedRoles: string[];
}

export type ResolvedQ4KConfig = ResolvedWeightLoadingConfig;

/** Options for loadWeights */
export interface LoadWeightsOptions {
  signal?: AbortSignal;
  partition?: import('../../../loader/loader-types.js').LoadOptions['partition'];
  storageContext?: PipelineStorageContext;
  loadingConfig?: LoadingConfigSchema;
  onProgress?: (info: { stage: string; progress: number }) => void;
  verifyHashes?: boolean;
  baseUrl?: string;
  resolvedKernelPath?: KernelPathSchema | null;
  reachableKernelPaths?: KernelPathSchema[];
  kernelPathSource?: KernelPathSource;
  keepF32Weights?: boolean;
  loaderDebug?: LoaderDebugConfigSchema | null;
  perLayerInputSession?: ExecutionV1PerLayerInputsSessionSchema | null;
  loader?: DopplerLoader;
}

/**
 * Load model weights via DopplerLoader.
 */
export function loadWeights(
  manifest: Manifest,
  modelConfig: ParsedModelConfig,
  options?: LoadWeightsOptions
): Promise<WeightLoadResult>;

export function resolveWeightLoadingConfig(
  manifest: Manifest,
  kernelPath?: KernelPathSchema | null,
  kernelPathSource?: KernelPathSource,
  keepF32Weights?: boolean
): ResolvedWeightLoadingConfig;

export const resolveQ4KConfig: typeof resolveWeightLoadingConfig;

/**
 * Apply Gemma chat template to a prompt.
 */
export function applyGemmaChatTemplate(prompt: string): string;

/**
 * Apply Llama 3 chat template to a prompt.
 */
export function applyLlama3ChatTemplate(prompt: string): string;

/**
 * Apply GPT-OSS chat template to a prompt.
 */
export function applyGptOssChatTemplate(prompt: string): string;

/**
 * Apply Gemma 4 chat template to a prompt (multimodal-aware).
 */
export function applyGemma4ChatTemplate(prompt: string, options?: { thinking?: boolean }): string;

/**
 * Apply Qwen chat template to a prompt.
 */
export function applyQwenChatTemplate(prompt: string, options?: { thinking?: boolean }): string;

/**
 * Apply chat template based on template type from config.
 */
export function applyChatTemplate(
  prompt: string,
  templateType: string | null | undefined,
  options?: { thinking?: boolean }
): string;

/**
 * Check if a token is a stop token.
 */
export function isStopToken(
  token: number,
  stopTokenIds: number[],
  eosTokenId?: number
): boolean;

/**
 * Initialize MoE router if model uses Mixture of Experts.
 */
export function initMoERouter(
  modelConfig: ParsedModelConfig,
  moeRoutingConfig: MoERoutingConfigSchema,
  layerWeights: Map<string, LayerWeights>
): MoERouter | null;

/**
 * Initialize speculative decoder if draft model is available.
 */
export function initSpeculativeDecoder(
  manifest: Manifest,
  speculativeConfig: SpeculativeConfigSchema
): SpeculativeDecoder | null;

/**
 * Fuse Q/K/V projection weights into a single QKV weight for optimized inference.
 */
export function fuseQKVWeights(
  layerWeights: Map<string, LayerWeights>,
  modelConfig: ParsedModelConfig,
  kernelPath?: KernelPathSchema | null,
  options?: {
    allowQ4K?: boolean;
    /** Generated weights join the same lifetime as their loaded source weights. */
    ownedBuffers?: Pick<Set<GPUBuffer>, 'add'>;
  }
): void;

/**
 * Initialize NVIDIA superchip emulation if enabled in runtime config.
 *
 * Creates an EmulationContext with virtual GPUs, CPUs, and interconnect
 * simulation for testing distributed inference patterns.
 *
 * @param runtimeConfig - Runtime configuration with emulation settings
 * @returns EmulationContext when enabled; null when emulation is disabled
 * @throws Error when emulation is enabled but unsupported or initialization fails
 */
export function initEmulation(
  runtimeConfig: RuntimeConfigSchema
): Promise<EmulationContext | null>;

/**
 * Destroy emulation context and clean up resources.
 *
 * @param emulation - Emulation context to destroy
 */
export function destroyEmulation(
  emulation: EmulationContext | null
): Promise<void>;
