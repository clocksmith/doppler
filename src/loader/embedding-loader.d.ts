/**
 * Embedding Loader - Load embedding weights.
 *
 * Handles loading of token embedding weights with support for:
 * - GPU-resident and explicitly declared split weights
 * - F32 to F16 downcast
 * - WeightBuffer wrapping
 *
 * @module loader/embedding-loader
 */

import type {
  WeightBuffer,
  WeightLayout,
  CpuWeightBuffer,
  SplitWeightBuffer,
} from '../gpu/weight-buffer.js';
import type { TensorLocation } from './loader-types.js';
import type { WeightRepresentationPlan } from './weight-representation-plan.js';

/** Tensor loading function signature */
export type TensorLoader = (
  name: string,
  toGPU?: boolean,
  silent?: boolean
) => Promise<GPUBuffer | WeightBuffer | CpuWeightBuffer | SplitWeightBuffer | Float32Array | Uint8Array | null>;

/**
 * Context required for embedding loading.
 */
export interface EmbeddingLoaderContext {
  /** Tensor locations map */
  tensorLocations: Map<string, TensorLocation>;
  /** Load a tensor by name */
  loadTensor: TensorLoader;
  /** Load a shard byte range for GPU weight materialization */
  loadShardRange?: (index: number, offset: number, length: number) => Promise<ArrayBuffer>;
  /** Resolve weight layout from location */
  resolveWeightLayout: (loc: TensorLocation) => WeightLayout;
  /** GPU buffers to track for cleanup */
  gpuBuffers: Set<GPUBuffer>;
  /** Keep F32 weights (skip downcast) */
  keepF32Weights: boolean;
  /** Preserve F32 embeddings when manifest quantization requires F32 embedding weights */
  preserveF32Embeddings?: boolean;
  /** Host shader-f16 capability used by GPU weight materialization preflight */
  hostHasShaderF16?: boolean | null;
  /** Manifest-declared embedding kernel identity. */
  embeddingKernel?: {
    kernel?: string;
    entry?: string;
  } | null;
  /** Storage each tensor's readers need; a packed-only Q4_K table keeps its stored bytes. */
  weightRepresentationPlan?: WeightRepresentationPlan | null;
}

/** Result of embedding loading */
export type EmbeddingResult = GPUBuffer | WeightBuffer | CpuWeightBuffer | SplitWeightBuffer | Float32Array | null;

/**
 * Load embedding weights.
 *
 * @param ctx - Embedding loader context
 * @returns Loaded embeddings or null if not found
 */
export declare function loadEmbeddings(ctx: EmbeddingLoaderContext): Promise<EmbeddingResult>;
