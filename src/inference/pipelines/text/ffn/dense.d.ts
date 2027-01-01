/**
 * Dense FFN Operations
 *
 * Handles standard dense (non-MoE) FFN computations including:
 * - Gate/Up -> Activation -> Down projections
 * - Fused FFN variants
 * - Fused Down+Norm optimization
 *
 * @module inference/pipelines/text/ffn/dense
 */

import type { Tensor } from '../../../../gpu/tensor.js';
import type { WeightBuffer } from '../../../../gpu/weight-buffer.js';
import type { LayerContext, LayerWeights } from '../types.js';

export type GateUpPathMode = 'fused' | 'split' | 'implicit';

export type GateUpPathReason =
  | 'missing-context'
  | 'explicit-fused-variant'
  | 'explicit-step-precision'
  | 'non-q4k-prefill-steps'
  | 'variant-separate-gate-up'
  | 'multirow-tiled-prefill-variant'
  | 'implicit-rule-selection';

export declare function resolveGateUpPathDecision(options?: {
  kernelPath?: Record<string, unknown> | null;
  phase?: 'prefill' | 'decode' | null;
  layerIdx?: number;
  numTokens?: number;
}): {
  mode: GateUpPathMode;
  reason: GateUpPathReason;
};

export declare function resolveGateUpPathMode(options?: {
  kernelPath?: Record<string, unknown> | null;
  phase?: 'prefill' | 'decode' | null;
  layerIdx?: number;
  numTokens?: number;
}): GateUpPathMode;

export declare function resolveDenseGateUpExecutionDecision(options?: {
  kernelPath?: Record<string, unknown> | null;
  phase?: 'prefill' | 'decode' | null;
  layerIdx?: number;
  numTokens?: number;
  hasGate?: boolean;
  hasUp?: boolean;
  hasDown?: boolean;
  hasFusedWeights?: boolean;
  inputIsSupported?: boolean;
  hasLoRA?: boolean;
  gateDtype?: string | null;
  upDtype?: string | null;
  dtypeMatches?: boolean;
  dtypeSupported?: boolean;
  hasQ4KMaterialization?: boolean;
  activationDtype?: string | null;
  f16BatchSupported?: boolean;
  useLargeBatchF16F32FusedGateUp?: boolean;
  hiddenSizeAligned32?: boolean;
  useDoubleWideMlp?: boolean;
  requiresRotationActivation?: boolean;
}): {
  gateUpPathMode: GateUpPathMode;
  gateUpPathReason: GateUpPathReason;
  splitPrefillF16FusionAllowed: boolean;
  useFusedGateUpByRule: boolean;
  useFusedGateUp: boolean;
};

export declare function resolveFusedGateUpWeights(
  layerWeights: LayerWeights | undefined,
  options?: {
    activationDtype?: 'f16' | 'f32' | null;
    hiddenSize?: number;
    kernelPath?: Record<string, unknown> | null;
    phase?: 'prefill' | 'decode' | null;
    layerIdx?: number;
  }
): {
  gate: GPUBuffer | WeightBuffer | null;
  up: GPUBuffer | WeightBuffer | null;
  gateDtype: string | null;
  upDtype: string | null;
  hasQ4KMaterialization: boolean;
};

export declare function resolveDenseFFNMatmulStepDtype(options?: {
  role?: string | null;
  phase?: 'prefill' | 'decode' | null;
  layerIdx?: number;
  kernelPath?: Record<string, unknown> | null;
  fallback?: 'f16' | 'f32' | null;
  field?: 'inputDtype' | 'outputDtype';
  ffnStepPrecision?: {
    inputDtype?: 'f16' | 'f32' | null;
    outputDtype?: 'f16' | 'f32' | null;
  } | null;
}): 'f16' | 'f32' | null;

export declare function resolveDenseFFNFusedPathDtypes(options?: {
  phase?: 'prefill' | 'decode' | null;
  layerIdx?: number;
  kernelPath?: Record<string, unknown> | null;
  fallbackInputDtype?: 'f16' | 'f32' | null;
  fallbackOutputDtype?: 'f16' | 'f32' | null;
  ffnStepPrecision?: {
    inputDtype?: 'f16' | 'f32' | null;
    outputDtype?: 'f16' | 'f32' | null;
  } | null;
}): {
  fusedGateUpInputDtype: 'f16' | 'f32' | null;
  fusedGateUpOutputDtype: 'f16' | 'f32' | null;
  downInputDtype: 'f16' | 'f32' | null;
};

export declare function resolveFusedGateUpPipelineConstants(options?: {
  phase?: 'prefill' | 'decode' | null;
  layerIdx?: number;
  kernelPath?: Record<string, unknown> | null;
}): Record<string, number | boolean> | null;

export declare function resolveFusedGateUpVariant(options?: {
  phase?: 'prefill' | 'decode' | null;
}): string | null;

export declare function canUseNativeF16FusedGateUp(options?: {
  inputDtype?: 'f16' | 'f32' | null;
  gateDtype?: string | null;
  hasF16?: boolean;
}): boolean;

export declare function canFuseSplitPrefillF16GateUpPath(options?: {
  kernelPath?: Record<string, unknown> | null;
  phase?: 'prefill' | 'decode' | null;
  layerIdx?: number;
  gateDtype?: string | null;
  upDtype?: string | null;
}): boolean;

/**
 * Run dense (non-MoE) FFN on GPU.
 */
export declare function runDenseFFNGPU(
  layerIdx: number,
  inputTensor: Tensor,
  numTokens: number,
  context: LayerContext,
  layerWeights: LayerWeights | undefined
): Promise<Tensor>;

/**
 * Run dense FFN with fused down projection + post-FFN norm.
 * Used for sandwich norm architectures when conditions allow fusion.
 */
export declare function runDenseFFNWithFusedPostNormGPU(
  layerIdx: number,
  inputTensor: Tensor,
  numTokens: number,
  context: LayerContext,
  layerWeights: LayerWeights,
  residualTensor: Tensor,
  eps: number,
  transposeB: boolean,
  outputBuffer?: GPUBuffer | null
): Promise<Tensor>;
