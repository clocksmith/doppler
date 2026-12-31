import type { KernelPathSchema } from "../../../../config/schema/index.js";
import type { RuntimeConfigSchema } from "../../../../config/schema/index.js";
import type { KernelPathSource } from "../../../../config/kernel-path-loader.js";

export function attachPreparedDecodeWorkspace(
  enabled: boolean,
  recorder: import("../../../../gpu/command-recorder.js").CommandRecorder | null | undefined,
  context: import("../types.js").LayerContext,
  device: GPUDevice
): import("../../../../gpu/prepared-decode-workspace.js").PreparedDecodeWorkspace | null;

export interface StaticExecutionPlan {
  id: 'primary' | 'finiteness-fallback';
  source: string;
  kernelPath: KernelPathSchema | null;
  kernelPathId: string | null;
  kernelPathSource: KernelPathSource | 'rule' | 'self' | 'none';
  activationDtype: 'f16' | 'f32';
  activationPrecision?: 'two-f32';
  activationComponents?: 2;
  activationElementStrideBytes?: 8;
  finitenessGuardEnabled: boolean;
  finitenessOnTrigger: 'error' | 'fallback-plan';
  finitenessAbsThreshold: number;
  finitenessIncludeNonFinite: boolean;
  deferredRoundingWindowTokens: number;
  defaultDisableCommandBatching: boolean;
  defaultDisableMultiTokenDecode: boolean;
  defaultBatchSize: number;
  defaultStopCheckMode: 'batch' | 'per-token';
  defaultMaxTokens: number;
  readbackInterval: number | null;
  readbackMode: 'sequential' | 'overlapped' | 'auto';
  tokensPerSubmit?: number | null;
  maxBatchDecodeTokens?: number | null;
  ringTokens: number | null;
  ringStop: number | null;
  ringStaging: number | null;
}

export interface ExecutionPlanState {
  /**
   * Mutable per-generator state; do not share one instance across concurrent generation sessions.
   */
  primaryPlan: StaticExecutionPlan;
  fallbackPlan: StaticExecutionPlan | null;
  activePlanId: 'primary' | 'finiteness-fallback';
}

export interface ExecutionSessionPlan {
  planId: 'primary' | 'finiteness-fallback';
  source: string;
  kernelPath: KernelPathSchema | null;
  kernelPathId: string | null;
  activationDtype: 'f16' | 'f32';
  activationPrecision?: 'two-f32';
  activationComponents?: 2;
  activationElementStrideBytes?: 8;
  finitenessGuardEnabled: boolean;
  finitenessOnTrigger: 'error' | 'fallback-plan';
  finitenessAbsThreshold: number;
  finitenessIncludeNonFinite: boolean;
  deferredRoundingWindowTokens: number;
  disableCommandBatching: boolean;
  disableMultiTokenDecode: boolean;
  batchSize: number;
  stopCheckMode: 'batch' | 'per-token';
  maxTokens: number;
  readbackInterval: number | null;
  readbackMode: 'sequential' | 'overlapped' | 'auto';
  tokensPerSubmit?: number | null;
  maxBatchDecodeTokens?: number | null;
  ringTokens: number | null;
  ringStop: number | null;
  ringStaging: number | null;
  overrides: {
    disableCommandBatching?: boolean;
    disableMultiTokenDecode?: boolean;
    batchSize?: number;
    stopCheckMode?: 'batch' | 'per-token';
    maxTokens?: number;
    readbackInterval?: number;
    tokensPerSubmit?: number | null;
    ringTokens?: number;
    ringStop?: number;
    ringStaging?: number;
  };
}

export interface ExecutionPlanCompileOptions {
  manifest?: import("../config.js").Manifest | null;
  runtimeConfig: RuntimeConfigSchema;
  resolvedKernelPath: KernelPathSchema | null;
  kernelPathSource?: KernelPathSource | 'none';
}

export declare function compileExecutionPlanState(options: ExecutionPlanCompileOptions): ExecutionPlanState;
export declare function hasFallbackExecutionPlan(container: { executionPlanState?: ExecutionPlanState } | ExecutionPlanState): boolean;
export declare function resolveActiveExecutionPlan(container: { executionPlanState?: ExecutionPlanState } | ExecutionPlanState): StaticExecutionPlan;
export declare function setActiveExecutionPlan(
  container: { executionPlanState?: ExecutionPlanState } | ExecutionPlanState,
  planId: 'primary' | 'finiteness-fallback'
): StaticExecutionPlan;
export declare function resetActiveExecutionPlan(container: { executionPlanState?: ExecutionPlanState } | ExecutionPlanState): StaticExecutionPlan;
export declare function activateFallbackExecutionPlan(
  container: { executionPlanState?: ExecutionPlanState } | ExecutionPlanState
): StaticExecutionPlan | null;

export declare function resolveExecutionSessionPlan(
  container: { executionPlanState?: ExecutionPlanState } | ExecutionPlanState,
  options?: {
    disableCommandBatching?: boolean;
    disableMultiTokenDecode?: boolean;
    batchSize?: number;
    stopCheckMode?: 'batch' | 'per-token';
    maxTokens?: number;
    readbackInterval?: number;
    tokensPerSubmit?: number | null;
    ringTokens?: number;
    ringStop?: number;
    ringStaging?: number;
  }
): ExecutionSessionPlan;

export declare function rebaseExecutionSessionPlan(
  container: { executionPlanState?: ExecutionPlanState } | ExecutionPlanState,
  sessionPlan?: ExecutionSessionPlan | null
): ExecutionSessionPlan;

export declare function isBatchDecodeEnabled(config: {
  batchSize: number;
  useGPU: boolean;
  gpuSamplingAvailable: boolean;
  disableMultiTokenDecode: boolean;
  disableCommandBatching: boolean;
  isBdpaPagedLayout?: boolean;
  finitenessFallbackWindowOpen?: boolean;
  hasLinearAttentionLayers?: boolean;
  selfSpeculationEnabled?: boolean;
  hasRangeBackedPerLayerInputs?: boolean;
}): boolean;

export declare function resolveMaxBatchDecodeTokens(config: {
  hasHotVocabularyBatchDecode?: boolean;
  hasGpuSplitPerLayerInputs?: boolean;
  hasLinearAttentionLayers?: boolean;
  modelId?: string;
  activationDtype?: string;
  currentSeqLen?: number;
  maxDecodeTokens?: number;
  numLayers?: number;
  hiddenSize?: number;
}): number | null;

export declare function resolvePrefillRecorderChunkLayers(config: {
  configuredPrefillChunkLayers?: number;
  hasGpuSplitPerLayerInputs?: boolean;
  numTokens: number;
}): number;

export declare function isDecodeRecorderEnabled(config: {
  hasDevice: boolean;
  debug: boolean;
  disableCommandBatching: boolean;
  kvLayout?: string | null;
}): boolean;

export declare function isProfileDecodeRecorderEnabled(config: {
  hasDevice: boolean;
  debug: boolean;
  disableCommandBatching: boolean;
  kvLayout?: string | null;
}): boolean;
