/**
 * Final Weights Loader - Load final norm and LM head.
 *
 * Handles loading of:
 * - Final layer norm (offset applied at runtime when configured)
 * - LM head (output projection)
 * - Tied embeddings fallback
 *
 * @module loader/final-weights-loader
 */

import type {
  WeightBuffer,
  WeightLayout,
  CpuWeightBuffer,
  SplitWeightBuffer,
} from '../gpu/weight-buffer.js';
import type {
  ManifestEmbeddingPostprocessorSchema,
  ManifestEmbeddingProjectionSchema,
} from '../config/schema/index.js';
import type { TensorLocation } from './loader-types.js';
import type { DiffusionGemmaSelfConditioningWeights } from './loader-types.js';

export function requiresTiedEmbeddingLoad(tensorLocations: Map<string, TensorLocation>, tieWordEmbeddings: boolean): boolean;

/** Tensor loading function signature */
export type TensorLoader = (
  name: string,
  toGPU?: boolean,
  silent?: boolean,
  consumerRole?: string
) => Promise<GPUBuffer | WeightBuffer | Float32Array | Uint8Array | null>;

export interface LoadedEmbeddingProjection extends ManifestEmbeddingProjectionSchema {
  weight: Float32Array;
  bias: Float32Array | null;
}

export interface LoadedEmbeddingPostprocessor
  extends Omit<ManifestEmbeddingPostprocessorSchema, 'projections'> {
  projections: LoadedEmbeddingProjection[];
}

/**
 * Context required for final weights loading.
 */
export interface FinalWeightsContext {
  hyperConnections?: import("../config/schema/execution/hyper-connection-decoder.schema.js").ResolvedHyperConnections | null;
  /** Tensor locations map */
  tensorLocations: Map<string, TensorLocation>;
  weightRepresentationPlan?: import('./weight-representation-plan.js').WeightRepresentationPlan | null;
  /** Load a tensor by name */
  loadTensor: TensorLoader;
  loadShardRange?: (index: number, offset: number, length: number) => Promise<ArrayBuffer>;
  /** Check if model needs norm weight offset */
  needsNormWeightOffset: () => boolean;
  /** Check if large weight should stream to CPU */
  shouldStreamLargeWeight: (name: string, loc: TensorLocation, label: string) => boolean;
  /** Resolve weight layout from location */
  resolveWeightLayout: (loc: TensorLocation) => WeightLayout;
  /** Current embeddings (for tied embeddings fallback) */
  embeddings: GPUBuffer | WeightBuffer | CpuWeightBuffer | Float32Array | null;
  /** Optional embedding postprocessor declared by manifest */
  embeddingPostprocessor?: ManifestEmbeddingPostprocessorSchema | null;
  /** Optional exact tensor name for an additive LM-head bias. */
  lmHeadBiasTensor?: string | null;
  /** Optional exact tensor name for a final LayerNorm bias. */
  finalNormBiasTensor?: string | null;
  /** Manifest-owned DiffusionGemma self-conditioning enablement */
  diffusionGemmaSelfConditioning?: boolean;
  /** Manifest model type */
  modelType?: string | null;
  /** Whether LM head should fall back to tied embeddings */
  tieWordEmbeddings: boolean;
  /** GPU buffers to track for cleanup */
  gpuBuffers: Set<GPUBuffer>;
  /** GPU adapter capabilities for materialized dtype selection */
  gpuCapabilities?: import('../gpu/device.js').KernelCapabilities | null;
  /** Keep F32 weights (skip downcast) */
  keepF32Weights: boolean;
  /** Whether debug log for norm offset has been done */
  normOffsetDebugLogged: boolean;
}

/** Result of final weights loading */
export interface FinalWeightsResult {
  hyperConnectionMixer: import('../inference/pipelines/text/hyper-connection/decoder-layer.js').GatedResidualWeights | null;
  /** Final layer norm tensor */
  finalNorm: GPUBuffer | Float32Array | null;
  /** Optional final LayerNorm bias, held on CPU for embedding extraction. */
  finalNormBias: Float32Array | null;
  /** LM head tensor */
  lmHead: GPUBuffer | WeightBuffer | SplitWeightBuffer | CpuWeightBuffer | Float32Array | null;
  /** Optional additive LM-head bias, held on CPU for exact post-projection application. */
  lmHeadBias: Float32Array | null;
  /** Optional embedding-only postprocessor weights */
  embeddingPostprocessor: LoadedEmbeddingPostprocessor | null;
  /** Optional DiffusionGemma decoder self-conditioning weights */
  diffusionGemmaSelfConditioning: DiffusionGemmaSelfConditioningWeights | null;
  /** Whether norm offset debug was logged */
  normOffsetDebugLogged: boolean;
}

/**
 * Load final layer norm and LM head weights.
 *
 * @param ctx - Final weights loader context
 * @returns Loaded final weights
 */
export declare function loadFinalWeights(ctx: FinalWeightsContext): Promise<FinalWeightsResult>;
