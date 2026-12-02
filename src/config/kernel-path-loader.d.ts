/**
 * Kernel Path Loader
 *
 * Utility functions for kernel path objects and active kernel path singleton.
 * Registry loading removed in Phase 3 — kernel paths are now inline objects
 * resolved by execution graph transforms.
 *
 * @module config/kernel-path-loader
 */

import type {
  KernelPathSchema,
  KernelPathRef,
  KernelStepSchema,
} from "./schema/execution/kernel-path.schema.js";

/**
 * Return activation dtype required by a kernel path.
 * Returns null when the path does not specify an activation dtype.
 */
export function getKernelPathActivationDtype(
  path: KernelPathSchema | null
): string | null;

/**
 * Get the output dtype required by a kernel path.
 * Returns null when the path does not override output dtype.
 */
export function getKernelPathOutputDtype(
  path: KernelPathSchema | null
): string | null;

/**
 * Get the KV dtype for a kernel path.
 * Falls back to activationDtype if kvDtype is not set.
 */
export function getKernelPathKVDtype(
  path: KernelPathSchema | null
): string | null;

/**
 * Resolve a kernel path reference to a full schema object.
 * After registry removal (Phase 3), only object refs are supported.
 * String-based registry lookups throw an error.
 */
export function resolveKernelPath(ref: KernelPathRef): KernelPathSchema | null;

/**
 * Resolve layer index template in weight references.
 * Replaces {L} with the actual layer index.
 */
export function resolveWeightRef(template: string, layerIndex: number): string;

/**
 * Get steps for a specific layer, applying any overrides.
 */
export function getLayerSteps(
  path: KernelPathSchema,
  layerIndex: number,
  phase: 'prefill' | 'decode'
): KernelStepSchema[];

/**
 * Validate a kernel path schema.
 */
export function validateKernelPath(path: KernelPathSchema): string[];

export type KernelPathPhase = 'prefill' | 'decode';
export type KernelPathSection = 'layer' | 'preLayer' | 'postLayer' | 'sampling';
export type KernelPathSource =
  | 'config'
  | 'model'
  | 'manifest'
  | 'execution-v1'
  | 'execution-v1-transform'
  | 'none';
export interface KernelPathPolicy {
  mode: 'locked' | 'capability-aware';
  sourceScope: KernelPathSource[];
  allowSources?: KernelPathSource[];
  onIncompatible: 'error' | 'remap';
}

export function getKernelPathMatmulVariant(
  role: string | undefined,
  phase: KernelPathPhase,
  layerIndex?: number,
  path?: KernelPathSchema | null
): string | null;

export function getKernelPathMatmulConstants(
  role: string | undefined,
  phase: KernelPathPhase,
  layerIndex?: number,
  path?: KernelPathSchema | null
): Record<string, number | boolean> | null;

/** Return true when the selected graph consumes packed BF16 weights directly. */
export function kernelPathRequiresBF16Weights(path?: KernelPathSchema | null): boolean;

/** Return true when the selected graph consumes the registry-declared weight dtype. */
export function kernelPathRequiresWeightDtype(
  path: KernelPathSchema | null | undefined,
  weightDtype: string,
  operation?: string
): boolean;

export function getKernelPathMatmulPrecision(
  role: string | undefined,
  phase: KernelPathPhase,
  layerIndex?: number,
  path?: KernelPathSchema | null
): {
  activationDtype?: 'f16' | 'f32';
  kvDtype?: 'f16' | 'f32';
  inputDtype?: 'f16' | 'f32';
  outputDtype?: 'f16' | 'f32';
} | null;

/** Resolve one exact RMSNorm step without hardware-driven substitution. */
export function getKernelPathRMSNormSpec(
  op: string | undefined,
  section: KernelPathSection | undefined,
  phase: KernelPathPhase | undefined,
  layerIndex: number | undefined,
  path: KernelPathSchema | null | undefined
): { variant: string; inputDtype: 'f16' | 'f32'; constants: Record<string, number | boolean> | null } | null;

/** True when any step of the path declares Q/K head normalization (`q_norm` or `k_norm`). */
export function kernelPathDeclaresQKNorm(path: KernelPathSchema | null | undefined): boolean;

/**
 * The program a layer's `q_norm` or `k_norm` step declares, resolved like the other norm roles.
 * Null only when the path declares neither op anywhere (graphs signed before the steps existed).
 * Once declared, a missing or duplicated step for a role, layer and phase fails.
 */
export function getKernelPathQKNormSpec(
  op: 'q_norm' | 'k_norm',
  phase: KernelPathPhase,
  layerIndex: number,
  path: KernelPathSchema | null | undefined
): { variant: string; inputDtype: 'f16' | 'f32'; constants: Record<string, number | boolean> | null } | null;

export function getKernelPathActivationSpec(
  op: string,
  phase: KernelPathPhase | undefined,
  layerIndex: number | undefined,
  path?: KernelPathSchema | null
): { variant: string; constants: Record<string, number | boolean> | null } | null;

export function getKernelPathStepPrecision(
  op: string | undefined,
  section: KernelPathSection,
  phase: KernelPathPhase,
  layerIndex?: number,
  path?: KernelPathSchema | null
): {
  activationDtype?: 'f16' | 'f32';
  kvDtype?: 'f16' | 'f32';
  inputDtype?: 'f16' | 'f32';
  outputDtype?: 'f16' | 'f32';
} | null;

export function getKernelPathAttentionVariant(
  phase: KernelPathPhase,
  layerIndex?: number,
  path?: KernelPathSchema | null
): string | null;

export function getKernelPathAttentionPrecision(
  phase: KernelPathPhase,
  layerIndex?: number,
  path?: KernelPathSchema | null
): {
  activationDtype?: 'f16' | 'f32';
  kvDtype?: 'f16' | 'f32';
  inputDtype?: 'f16' | 'f32';
  outputDtype?: 'f16' | 'f32';
} | null;

/**
 * Set the active kernel path for the current pipeline.
 * Called by Pipeline when resolving kernel path.
 */
export function setActiveKernelPath(
  path: KernelPathSchema | null,
  source?: KernelPathSource,
  policy?: KernelPathPolicy | null
): void;

/**
 * Get the active kernel path.
 */
export function getActiveKernelPath(): KernelPathSchema | null;

export function getActiveKernelPathSource(): KernelPathSource;
export function getActiveKernelPathPolicy(): KernelPathPolicy;

export function getKernelPathStrict(): boolean;

export function resolveUniqueLayerStep(
  kernelPath: KernelPathSchema,
  layerIdx: number,
  phase: 'decode' | 'prefill',
  stepOp: string,
  kernelOp?: string
): {
  present: boolean;
  step: KernelStepSchema | null;
  config: import('./kernel-registry-contract.js').KernelConfig | null;
};

/**
 * Check if a kernel path uses fused Q4K matmul.
 */
export function isKernelPathFusedQ4K(path?: KernelPathSchema | null): boolean;

/**
 * Check if a kernel path requires matmul weights to stay in F32.
 */
export function kernelPathRequiresF32MatmulWeights(path?: KernelPathSchema | null): boolean;

/**
 * Check if the active kernel path uses fused Q4K matmul.
 */
export function isActiveKernelPathFusedQ4K(): boolean;

/**
 * Check if a kernel path uses dequant (non-fused) Q4K matmul.
 */
export function isKernelPathDequant(path?: KernelPathSchema | null): boolean;

/**
 * Check if the active kernel path uses dequant (non-fused) Q4K matmul.
 */
export function isActiveKernelPathDequant(): boolean;

/**
 * Format kernel path for logging.
 */
export function formatKernelPath(path: KernelPathSchema): string;

/**
 * Get summary statistics for a kernel path.
 */
export function getKernelPathStats(path: KernelPathSchema): {
  decodeSteps: number;
  prefillSteps: number;
  uniqueKernels: number;
  hasLayerOverrides: boolean;
};

export function getKernelPathStepConfig(
  operation: string,
  step: Pick<KernelStepSchema, 'kernel' | 'entry' | 'constants'> | null | undefined,
  phase?: 'prefill' | 'decode' | null
): import('./kernel-registry-contract.js').KernelConfig | null;
