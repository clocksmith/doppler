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
