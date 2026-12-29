import type { RoPEPrecomputeDispatchPlan } from './rope-precompute.js';
export declare function requirePositiveInteger(value: unknown, label: string, context?: string): number;
export declare function requireNonNegativeInteger(value: unknown, label: string, context?: string): number;

/** Refuses a partition that can cross a physical subgroup, including unknown ranges. */
export function assertSubgroupPartition(lanes: number, info: {
  subgroupMinSize?: number | null; subgroupMaxSize?: number | null;
} | null | undefined): void;
/** The adapter's subgroup size when it is fixed, or null when it varies or is unknown. */
export function fixedSubgroupSize(info: {
  subgroupMinSize?: number | null; subgroupMaxSize?: number | null;
} | null | undefined): number | null;
/** True when every subgroup has exactly this many lanes and shaders can read their subgroup number. */
export function supportsNumberedSubgroups(capabilities: {
  hasSubgroups?: boolean; wgslLanguageFeatures?: readonly string[];
  adapterInfo?: { subgroupMinSize?: number | null; subgroupMaxSize?: number | null } | null;
} | null | undefined, lanes: number): boolean;
/** True when every physical subgroup size in the adapter range is a positive multiple of `lanes` and `subgroup_id` is available. */
export function supportsSubgroupPartitions(capabilities: {
  hasSubgroups?: boolean; wgslLanguageFeatures?: readonly string[];
  adapterInfo?: { subgroupMinSize?: number | null; subgroupMaxSize?: number | null } | null;
} | null | undefined, lanes: number): boolean;
export declare function planSplitQKVDispatch(totalElements: number): [number, number, 1];
export declare function planRoPEPrecomputeDispatch(device: Pick<GPUDevice, 'limits'> | null | undefined, count: number): RoPEPrecomputeDispatchPlan;

/** Continue a dispatch in the second dimension once the first is full. */
export declare function spreadWorkgroups(workgroups: number): [number, number, 1];

export declare function planStridedDispatch(
  target: { device?: GPUDevice | null } | null | undefined, count: number
): { dispatchStride: number; workgroups: [number, number, number] };

export declare function assertQKVSizes(
  kernel: string,
  options: { qSize: number; kSize: number; vSize: number; numHeads: number; numKVHeads: number; headDim: number }
): void;

export type SubgroupRequirementPhase = 'prefill' | 'decode' | 'preLayer' | 'postLayer' | 'sampling' | 'manifest';

export interface SubgroupRequirementEntry {
  readonly op: string;
  readonly variant: string;
  readonly kernel: string;
  readonly entry: string;
  readonly phase: SubgroupRequirementPhase;
  readonly subgroupPartitionLanes: number | null;
  readonly exactSubgroupSize: number | null;
}

export interface UnresolvedSubgroupStepEntry {
  readonly op: string;
  readonly kernel: string;
  readonly entry: string;
  readonly phase: SubgroupRequirementPhase;
  readonly candidatePartitionLanes: readonly number[];
  readonly candidateExactSubgroupSizes: readonly number[];
}

export interface SubgroupRequirementsSummary {
  readonly subgroupPartitionLanes: readonly number[];
  readonly exactSubgroupSizes: readonly number[];
  readonly requirements: readonly SubgroupRequirementEntry[];
  readonly unresolvedAmbiguousSteps: readonly UnresolvedSubgroupStepEntry[];
}

export interface DescribeSubgroupRequirementsOptions {
  manifest?: {
    modelId?: string;
    inference?: {
      execution?: {
        kernels?: Record<string, { kernel: string; entry?: string; constants?: Record<string, unknown> }>;
      } | null;
    } | null;
  } | null;
  kernelPath?: import('../../config/schema/execution/kernel-path.schema.js').KernelPathSchema | null;
  modelConfig?: { numLayers?: number | null; layerTypes?: readonly string[] | null } | null;
  layerRange?: readonly number[] | null;
  hasEmbedding?: boolean;
  hasLmHead?: boolean;
}

export declare function describeSubgroupRequirements(
  options?: DescribeSubgroupRequirementsOptions
): SubgroupRequirementsSummary;
