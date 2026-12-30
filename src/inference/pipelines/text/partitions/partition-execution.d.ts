import type { PrefillPolicyState } from '../generator/prefill/prefill-policy.js';
import type { PipelineState } from "../state.js";
import type { AnyLayerPartitionPlan } from "../execution/layer-partition-contract.js";
import type { GpuLogitsResult } from "../generator/sampling/token-selection.js";
import type { LogitsConfig, LogitsWeights } from "../logits/types.js";
import type { PartitionTiming } from './resident-partition-contract.js';
export type PartitionExecutionState = PipelineState & {
  getExpertLoadingStats?: () => import('../expert-loading-stats.js').ExpertLoadingStats;
  visionCapable?: boolean; audioCapable?: boolean; operatorDiagnostics?: unknown;
  modelPartition?: { plan: AnyLayerPartitionPlan; index: number } | null;
};
export interface PartitionGreedyArgmaxOptions {
  padTokenId: number | null;
}
export function assertPartitionExecutionSupported(state: PartitionExecutionState, plan: AnyLayerPartitionPlan, requireAdapter?: boolean): void;
export function canRecordPartitionLogits(
  weights: Partial<LogitsWeights> | null | undefined,
  config: (Partial<LogitsConfig> & { largeWeights?: Partial<import('../../../../config/schema/index.js').LargeWeightConfigSchema> & { gpuNeedsChunking?: boolean } }) | null | undefined
): boolean;
export type ExecutePartitionChunk = (state: PartitionExecutionState,
  input: {
    numTokens: number; tokenIds?: number[]; activationBytes?: ArrayBuffer | ArrayBufferView;
    greedyArgmax?: PartitionGreedyArgmaxOptions | null;
  },
  signal: AbortSignal, prefill: boolean, finalChunk: boolean) => Promise<{
    activationBytes?: ArrayBuffer; logits?: GpuLogitsResult;
    sampledTokenId?: number; sampledReadbackMs?: number; timing: PartitionTiming;
  }>;
export function executePartitionLayers(state: PartitionExecutionState,
  input: {
    numTokens: number; tokenIds?: number[]; activationBytes?: ArrayBuffer | ArrayBufferView;
    greedyArgmax?: PartitionGreedyArgmaxOptions | null;
  },
  signal: AbortSignal): Promise<(
    | { activationBytes: ArrayBuffer; logits?: never; sampledTokenId?: never; sampledReadbackMs?: never }
    | { logits: GpuLogitsResult; activationBytes?: never; sampledTokenId?: never; sampledReadbackMs?: never }
    | { sampledTokenId: number; sampledReadbackMs: number; logits?: never; activationBytes?: never }
  ) & { timing: PartitionTiming }>;

/** Preserve the owner's complete loader/cache policy while selecting the phase's recording mode. */
export function shouldRecordPartitionLayers(state: PrefillPolicyState & { currentSeqLen: number },
  disableCommandBatching: boolean, prefill: boolean, finalChunk: boolean): boolean;
