/**
 * Loader Types
 *
 * Type definitions for the DopplerLoader.
 *
 * @module loader/loader-types
 */

import type { CpuWeightBuffer, WeightBuffer } from '../gpu/weight-buffer.js';
import type { TensorRole } from '../config/schema/index.js';
import type { TensorPhysicalStorageDescriptor } from '../formats/rdrr/types.js';
import type { TensorSourceTransform } from '../formats/rdrr/index.js';
import type { FunctionalDescriptorManifest } from '../formats/rdrr/functional-descriptor.js';

/**
 * Tensor location in loaded model
 */
export interface TensorLocation {
  shardIndex?: number;
  offset?: number;
  size: number;
  shape: number[];
  dtype: string;
  role: TensorRole;
  group?: string;
  spans?: Array<{ shardIndex: number; offset: number; size: number }>;
  /** Weight storage layout: 'column' means pre-transposed for faster matmul */
  layout?: 'row' | 'column';
  /** Original shape before transpose (if layout is 'column') */
  originalShape?: number[];
  /** Optional direct-source transform applied before dtype-specific loading */
  sourceTransform?: TensorSourceTransform;
  storage?: TensorPhysicalStorageDescriptor;
  /** Parsed manifoldgguf descriptor for FUNCTIONAL_DESCRIPTOR tensors */
  descriptorManifest?: FunctionalDescriptorManifest;
}

/**
 * Loaded layer weights
 */
export interface LayerWeights {
  hyperConnections?: import('./hyper-connection-loader.js').HyperConnectionLayerWeights['hyperConnections'];
  qsaIndexer?: import('./hyper-connection-loader.js').HyperConnectionLayerWeights['qsaIndexer'];
  ple?: import('./hyper-connection-loader.js').HyperConnectionLayerWeights['ple'];
  inputNorm: GPUBuffer | Float32Array | null;
  inputNormBias?: GPUBuffer | Float32Array | null;
  qProj: GPUBuffer | WeightBuffer | Float32Array | null;
  qGateProj?: GPUBuffer | WeightBuffer | Float32Array | null;
  qProjBias?: GPUBuffer | Float32Array | null;
  kProj: GPUBuffer | WeightBuffer | Float32Array | null;
  kProjBias?: GPUBuffer | Float32Array | null;
  vProj: GPUBuffer | WeightBuffer | Float32Array | null;
  vProjBias?: GPUBuffer | Float32Array | null;
  oProj: GPUBuffer | WeightBuffer | Float32Array | null;
  oProjBias?: GPUBuffer | Float32Array | null;
  qkvProj?: GPUBuffer | WeightBuffer | Float32Array | null;
  qkvProjBias?: GPUBuffer | Float32Array | null;
  qkvSizes?: [number, number, number] | null;
  qkvDtype?: 'f16' | 'f32' | null;
  linearABProj?: WeightBuffer | null;
  linearQKVZProj?: WeightBuffer | null;
  linearInProjZ?: GPUBuffer | WeightBuffer | Float32Array | null;
  linearInProjA?: GPUBuffer | WeightBuffer | Float32Array | null;
  linearInProjB?: GPUBuffer | WeightBuffer | Float32Array | null;
  linearConv1D?: GPUBuffer | Float32Array | null;
  linearDtBias?: GPUBuffer | Float32Array | null;
  linearALog?: GPUBuffer | Float32Array | null;
  linearNorm?: GPUBuffer | Float32Array | null;
  qNorm: GPUBuffer | WeightBuffer | Float32Array | null;
  kNorm: GPUBuffer | WeightBuffer | Float32Array | null;
  postAttentionNorm: GPUBuffer | Float32Array | null;
  postAttentionNormBias?: GPUBuffer | Float32Array | null;
  preFeedforwardNorm: GPUBuffer | Float32Array | null;
  preFeedforwardNormBias?: GPUBuffer | Float32Array | null;
  preFeedforwardNorm2?: GPUBuffer | Float32Array | null;
  postFeedforwardNorm: GPUBuffer | Float32Array | null;
  postFeedforwardNormBias?: GPUBuffer | Float32Array | null;
  postFeedforwardNorm1?: GPUBuffer | Float32Array | null;
  postFeedforwardNorm2?: GPUBuffer | Float32Array | null;
  postNorm: GPUBuffer | Float32Array | null;
  postAttnNorm: GPUBuffer | Float32Array | null;
  convInProj?: GPUBuffer | WeightBuffer | Float32Array | null;
  convKernel?: GPUBuffer | WeightBuffer | Float32Array | null;
  convOutProj?: GPUBuffer | WeightBuffer | Float32Array | null;
  ffnGate: GPUBuffer | WeightBuffer | Float32Array | null;
  ffnGateBias?: GPUBuffer | Float32Array | null;
  ffnUp: GPUBuffer | WeightBuffer | Float32Array | null;
  ffnUpBias?: GPUBuffer | Float32Array | null;
  ffnDown: GPUBuffer | WeightBuffer | Float32Array | null;
  ffnDownBias?: GPUBuffer | Float32Array | null;
  /** Fused gate+up projection [intermediateSize*2, hiddenSize] for 2-pass FFN */
  ffnGateUp?: GPUBuffer | WeightBuffer | Float32Array | null;
  // Aliases for pipeline compatibility
  gate?: GPUBuffer | WeightBuffer | Float32Array | null;
  gateBias?: GPUBuffer | Float32Array | null;
  up?: GPUBuffer | WeightBuffer | Float32Array | null;
  upBias?: GPUBuffer | Float32Array | null;
  down?: GPUBuffer | WeightBuffer | Float32Array | null;
  downBias?: GPUBuffer | Float32Array | null;
  /** Fused gate+up for pipeline compatibility */
  gateUp?: GPUBuffer | WeightBuffer | Float32Array | null;
  routerWeight?: GPUBuffer | import('../gpu/weight-buffer.js').WeightBuffer | Float32Array | null;
  sharedExpertGate?: GPUBuffer | WeightBuffer | Float32Array | null;
  sharedExpertUp?: GPUBuffer | WeightBuffer | Float32Array | null;
  sharedExpertDown?: GPUBuffer | WeightBuffer | Float32Array | null;
  sharedExpertRouter?: GPUBuffer | WeightBuffer | Float32Array | null;
  routerBias?: GPUBuffer | Float32Array | null;
  routerScale?: GPUBuffer | Float32Array | null;
  routerPerExpertScale?: GPUBuffer | Float32Array | null;
  attentionSinks?: GPUBuffer | Float32Array | null;
  perLayerInputGate?: GPUBuffer | WeightBuffer | Float32Array | null;
  perLayerProjection?: GPUBuffer | WeightBuffer | Float32Array | null;
  postPerLayerInputNorm?: GPUBuffer | Float32Array | null;
  layerScalar?: GPUBuffer | Float32Array | null;
}

export interface DiffusionGemmaSelfConditioningWeights {
  preNorm: GPUBuffer | Float32Array;
  postNorm: GPUBuffer | Float32Array | null;
  gateProj: GPUBuffer | WeightBuffer | Float32Array;
  upProj: GPUBuffer | WeightBuffer | Float32Array;
  downProj: GPUBuffer | WeightBuffer | Float32Array;
}

export interface PerLayerInputWeights {
  embedTokensPerLayer: GPUBuffer | WeightBuffer | CpuWeightBuffer | Float32Array | null;
  embedTokensPerLayerSplit?: (GPUBuffer | WeightBuffer | CpuWeightBuffer | Float32Array | null)[] | null;
  perLayerModelProjection: GPUBuffer | WeightBuffer | Float32Array | null;
  perLayerProjectionNorm: GPUBuffer | Float32Array | null;
  perLayerModelProjectionInputActivationStaticScale?: number | null;
  perLayerModelProjectionOutputActivationStaticScale?: number | null;
}

/**
 * Loading progress information
 */
export interface LoadProgress {
  stage: 'manifest' | 'shards' | 'layers' | 'gpu_transfer' | 'experts' | 'complete';
  progress: number;
  /** Current layer index */
  layer?: number;
  /** Total layers */
  total?: number;
  /** Current shard index */
  shard?: number;
  /** Total shards */
  totalShards?: number;
  /** Bytes loaded so far */
  bytesLoaded?: number;
  /** Total bytes to load */
  totalBytes?: number;
  /** Loading speed in bytes per second */
  bytesPerSecond?: number;
  /** Human-readable message */
  message?: string;
}

/**
 * Loading options
 */
export interface LoadOptions {
  /** Cancellation is observed between awaited loading operations, before readiness. */
  signal?: AbortSignal;
  onProgress?: (progress: LoadProgress) => void;
  verifyHashes: boolean;
  /** Materialize only these decoder layers and their declared endpoint weights.
   * Artifact verification can still read shared shards outside this allocation. */
  partition?: { plan: import('../config/layer-partition-plan.js').AnyLayerPartitionPlan; index: number } | null;
}

export type LoaderLoadTimingPhase =
  | 'preflight'
  | 'tensorLocations'
  | 'embeddings'
  | 'layers'
  | 'finalWeights'
  | 'expertPreparation'
  | 'cleanup';

export interface LoaderLayerLoadTiming {
  count: number | null;
  totalMs: number | null;
  meanMs: number | null;
  maxMs: number | null;
  maxLayer: number | null;
}

export interface LoaderLoadTiming {
  schemaVersion: 1;
  source: 'doppler-loader';
  modelId: string | null;
  status: 'running' | 'complete' | 'failed';
  customShardLoader: boolean;
  byteAccountingMode: 'full-shard-progress' | 'custom-loader-read-progress';
  totalBytes: number | null;
  totalShards: number | null;
  bytesLoaded: number;
  shardsLoaded: number;
  bytesPerSecond: number | null;
  phasesMs: Record<LoaderLoadTimingPhase, number | null>;
  expertPreparation: import('./experts/expert-preparation.js').ExpertPreparationReceipt | null;
  layers: LoaderLayerLoadTiming;
  totalMs: number | null;
  failedPhase: LoaderLoadTimingPhase | null;
  error: string | null;
}

/**
 * Shard load priority.
 */
export type ShardLoadPriority = 'high' | 'low';

/**
 * Shard loading options.
 */
export interface ShardLoadOptions {
  priority?: ShardLoadPriority;
  /** Reject a range request rather than materializing a whole custom shard. */
  requireRange?: boolean;
}

/**
 * Custom shard loader options
 */
export interface CustomShardLoaderOptions {
  verify?: boolean;
  loadShardRange?: CustomShardRangeLoader;
  loadShardRangeInto?: CustomShardRangeIntoLoader | null;
  rangeLease?: import('../storage/verified-piece-gather.js').VerifiedRangeLeasePort | null;
  streamShardRange?: CustomShardStreamLoader;
  loadAuxiliaryFile?: CustomAuxiliaryFileLoader | null;
}

/**
 * Custom shard loader function
 */
export type CustomShardLoader = (
  shardIndex: number
) => Promise<ArrayBuffer | Uint8Array>;

/**
 * Custom shard range loader function
 */
/** Fill caller-owned bytes; do not retain or mutate the view after resolution. */
export type CustomShardRangeIntoLoader = (shardIndex: number, offset: number, destination: Uint8Array) => Promise<number>;

export type CustomShardRangeLoader = (
  shardIndex: number,
  offset: number,
  length?: number | null
) => Promise<ArrayBuffer | Uint8Array>;

/**
 * Custom shard range stream options
 */
export interface CustomShardStreamOptions {
  chunkBytes?: number;
  /** Audited read-only opt-in: allows retained shard sources to yield zero-copy views without copying. */
  borrowRetainedView?: boolean;
}

/**
 * Custom shard range stream loader function
 */
export type CustomShardStreamLoader = (
  shardIndex: number,
  offset?: number,
  length?: number | null,
  options?: CustomShardStreamOptions
) => AsyncIterable<Uint8Array>;

export type CustomAuxiliaryFileLoader = (
  path: string
) => Promise<ArrayBuffer | Uint8Array | null | undefined>;

/**
 * Loader statistics
 */
export interface LoaderStats {
  modelId: string | null;
  isLoaded: boolean;
  isMoE: boolean;
  isUnifiedMemory: boolean;
  layersLoaded: number;
  expertsLoaded: number;
  gpuBuffers: number;
  loadTiming?: LoaderLoadTiming | null;
}

/**
 * GPU kernel capabilities
 */
export interface KernelCapabilities {
  hasF16: boolean;
  hasSubgroups: boolean;
}

/**
 * Q4K loading configuration.
 */
export interface Q4KConfig {
  representationPaths?: import("../config/schema/execution/kernel-path.schema.js").KernelPathSchema[];
  /** Use fused Q4K matmul kernels (keeps raw quantized weights) */
  useFusedQ4K: boolean;
  /** Q4K layout: 'row' = fused kernel (fast), 'col' = dequant fallback */
  q4kLayout: 'row' | 'col' | null;
  /** Keep weights as F32 (disable F16 downcasting) */
  keepF32Weights: boolean;
  /** Keep stored BF16 buffers packed for BF16-aware kernels. */
  keepBF16Weights?: boolean;
  /** Explicit dense/fused/mixed projection materialization mode */
  q4kMaterializationMode?: 'dense' | 'fused' | 'mixed';
  /** Tensor roles that must keep raw Q4K materialization because the execution graph pins a fused Q4K kernel */
  q4kFusedRoles?: string[];
  /** Roles with only packed consumers across all selected phases and layers. */
  q4kPackedOnlyRoles?: string[];
}

/**
 * Model config (flexible structure from manifest)
 */
export interface ModelConfig {
  num_hidden_layers?: number;
  blockCount?: number;
  text_config?: { num_hidden_layers?: number };
  n_layer?: number;
  num_local_experts?: number;
  num_experts?: number;
  architectures?: string[];
  model_type?: string;
  [key: string]: unknown;
}

/**
 * Shard source tracking
 */
export interface ShardSourceInfo {
  source: 'RAM' | 'OPFS' | 'custom' | 'network' | 'indexeddb' | 'memory' | 'storage' | string;
  elapsed: number;
  mode?: 'full' | 'range' | 'stream';
  path?:
    | 'cache'
    | 'custom-loader'
    | 'custom-range'
    | 'custom-stream'
    | 'custom-loader-slice'
    | 'custom-range-fallback'
    | 'backend-full'
    | 'backend-range'
    | 'backend-stream';
  fallback?:
    | 'none'
    | 'custom-range-unavailable'
    | 'custom-range-not-supported'
    | 'custom-stream-not-supported'
    | 'custom-stream-not-supported-resume'
    | 'custom-stream-interrupted'
    | 'custom-stream-interrupted-resume'
    | 'custom-stream-partial-resume'
    | 'custom-range-partial-retry';
}
