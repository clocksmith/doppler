/**
 * Attention Kernels
 *
 * Provides optimized attention operations with support for:
 * - Prefill and decode phases
 * - Causal masking
 * - Grouped-query attention (GQA)
 * - Multiple implementation tiers (tiled, streaming)
 * - F16/F32 KV cache support
 */

import type { Tensor } from '../tensor.js';
import type { CommandRecorder } from '../command-recorder.js';
import type { OutputBufferOptions } from './types.js';
import type { KernelPathSchema } from '../../config/schema/index.js';

/** Attention kernel options */
export interface AttentionOptions extends OutputBufferOptions {
  seqLen?: number;
  kvLen?: number;
  numKVHeads?: number;
  scale?: number;
  causal?: boolean;
  bidirectionalSpanStart?: number;
  bidirectionalSpanLength?: number;
  startPos?: number;
  slidingWindow?: number | null;
  /** Layer index for kernel path layer overrides */
  layerIdx?: number;
  /** Explicit kernel path context for variant selection (avoids global path state). */
  kernelPath?: KernelPathSchema | null;
  /** Gemma 2 attention softcapping: score = tanh(score / softcap) * softcap. 0 = disabled. */
  attnSoftcap?: number | null;
  /** Optional GPU buffer containing KV length (u32). When provided, kernel reads KV length from buffer. */
  kvLenBuffer?: GPUBuffer | null;
  /** Optional KV start offset for windowed attention (absolute position). */
  kvStart?: number;
  /** KV cache layout (contiguous, ring, paged). */
  kvLayout?: 'contiguous' | 'ring' | 'paged' | 'bdpa';
  /** Optional page table buffer for paged KV cache. */
  kvPageTable?: GPUBuffer | null;
  /** Page size for paged KV cache. */
  kvPageSize?: number;
  /** Optional indirect dispatch buffer for GPU-driven workgroup counts. */
  indirectBuffer?: GPUBuffer | null;
  /** Byte offset into indirect dispatch buffer (default: 0). */
  indirectOffset?: number;
  /** Optional f32 attention output gate tensor for profile-enabled decode epilogue fusion. */
  outputGate?: Tensor | null;
  /** Requires the resolved execution graph to select split/reduce flash prefill. */
  useFlashPrefill?: boolean;
  /** Legacy option accepted for compatibility; true is rejected before allocation. */
  useOrtFlashPrefill?: boolean;
}

export interface TieredAttentionOptions extends OutputBufferOptions {
  seqLen?: number;
  coldLen?: number;
  hotLen?: number;
  numKVHeads?: number;
  scale?: number;
  causal?: boolean;
  startPos?: number;
  attnSoftcap?: number | null;
  slidingWindow?: number | null;
  hotWindow?: number;
  hotStart?: number;
  coldPageTable?: GPUBuffer | null;
  coldPageSize?: number;
  coldLayout?: number;
  hotLayout?: number;
}

export interface TieredQuantAttentionOptions extends OutputBufferOptions {
  seqLen?: number;
  coldLen?: number;
  hotLen?: number;
  numKVHeads?: number;
  scale?: number;
  causal?: boolean;
  startPos?: number;
  attnSoftcap?: number | null;
  slidingWindow?: number | null;
  hotWindow?: number;
  hotStart?: number;
  packedStride?: number;
  residualPackedStride?: number;
  mode?: 'int8' | 'int4' | 'turboquant' | 'turboquant-prod';
  rotationMatrixBuffer?: GPUBuffer | null;
  codebookCentroidsBuffer?: GPUBuffer | null;
  residualKBuffer?: GPUBuffer | null;
  residualVBuffer?: GPUBuffer | null;
  residualNormsKBuffer?: GPUBuffer | null;
  residualNormsVBuffer?: GPUBuffer | null;
  qjlMatrixBuffer?: GPUBuffer | null;
}

export interface BDPAAttentionOptions extends OutputBufferOptions {
  seqLen?: number;
  kvLen?: number;
  numKVHeads?: number;
  scale?: number;
  causal?: boolean;
  startPos?: number;
  attnSoftcap?: number | null;
  slidingWindow?: number | null;
  ropeCos?: GPUBuffer | null;
  ropeSin?: GPUBuffer | null;
}

export type AttentionTier = 'subgroup' | 'tiled_large' | 'tiled_small' | 'streaming';

/**
 * Run attention operation
 */
export declare function runAttention(
  Q: Tensor,
  K: Tensor,
  V: Tensor,
  mask: GPUBuffer | null,
  numHeads: number,
  headDim: number,
  options?: AttentionOptions
): Promise<Tensor>;

/**
 * Record attention operation (batched, no submit)
 */
export declare function recordAttention(
  recorder: CommandRecorder,
  Q: Tensor,
  K: Tensor,
  V: Tensor,
  mask: GPUBuffer | null,
  numHeads: number,
  headDim: number,
  options?: AttentionOptions
): Promise<Tensor>;

export declare function runAttentionTiered(
  Q: Tensor,
  hotK: Tensor,
  hotV: Tensor,
  coldK: Tensor,
  coldV: Tensor,
  numHeads: number,
  headDim: number,
  options?: TieredAttentionOptions
): Promise<Tensor>;

export declare function recordAttentionTiered(
  recorder: CommandRecorder,
  Q: Tensor,
  hotK: Tensor,
  hotV: Tensor,
  coldK: Tensor,
  coldV: Tensor,
  numHeads: number,
  headDim: number,
  options?: TieredAttentionOptions
): Promise<Tensor>;

export declare function runAttentionTieredQuant(
  Q: Tensor,
  hotK: Tensor,
  hotV: Tensor,
  coldPackedK: GPUBuffer,
  coldPackedV: GPUBuffer,
  coldScalesK: GPUBuffer,
  coldScalesV: GPUBuffer,
  numHeads: number,
  headDim: number,
  options?: TieredQuantAttentionOptions
): Promise<Tensor>;

export declare function recordAttentionTieredQuant(
  recorder: CommandRecorder,
  Q: Tensor,
  hotK: Tensor,
  hotV: Tensor,
  coldPackedK: GPUBuffer,
  coldPackedV: GPUBuffer,
  coldScalesK: GPUBuffer,
  coldScalesV: GPUBuffer,
  numHeads: number,
  headDim: number,
  options?: TieredQuantAttentionOptions
): Promise<Tensor>;

export declare function runAttentionBDPA(
  Q: Tensor,
  basisK: Tensor,
  basisV: Tensor,
  pagedK: GPUBuffer,
  pagedV: GPUBuffer,
  index: GPUBuffer,
  numHeads: number,
  headDim: number,
  options?: BDPAAttentionOptions
): Promise<Tensor>;

export declare function recordAttentionBDPA(
  recorder: CommandRecorder,
  Q: Tensor,
  basisK: Tensor,
  basisV: Tensor,
  pagedK: GPUBuffer,
  pagedV: GPUBuffer,
  index: GPUBuffer,
  numHeads: number,
  headDim: number,
  options?: BDPAAttentionOptions
): Promise<Tensor>;

export declare function resolveAttentionPlanForTest(
  seqLen: number,
  kvLen: number,
  headDim: number,
  numHeads: number,
  kvDtype: 'f16' | 'f32',
  qDtype: 'f16' | 'f32',
  sharedLimit: number,
  caps: { hasSubgroups: boolean; hasF16?: boolean },
  layerIdx?: number,
  isPaged?: boolean,
  kernelPath?: KernelPathSchema | null
): {
  tier: AttentionTier;
  variant: string;
  workgroups: number;
  useF16KV: boolean;
  isDecode: boolean;
};

/**
 * Run contiguous-quantized attention (submit + wait).
 * Types mirror runAttentionTieredQuant above.
 */
export declare function runAttentionContiguousQuant(
  Q: Tensor,
  packedK: GPUBuffer,
  packedV: GPUBuffer,
  scalesK: GPUBuffer,
  scalesV: GPUBuffer,
  numHeads: number,
  headDim: number,
  options?: AttentionOptions
): Promise<Tensor>;

/** Record contiguous-quantized attention onto a CommandRecorder. */
export declare function recordAttentionContiguousQuant(
  recorder: CommandRecorder,
  Q: Tensor,
  packedK: GPUBuffer,
  packedV: GPUBuffer,
  scalesK: GPUBuffer,
  scalesV: GPUBuffer,
  numHeads: number,
  headDim: number,
  options?: AttentionOptions
): Promise<Tensor>;
