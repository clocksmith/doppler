export interface ManifestGpuNeeds {
  modelId: string | null;
  /** The WebGPU features the kernels named by the manifest's execution graph require, sorted. */
  required: string[];
  /** Those of `required` that this kernel path policy lets a capability transform do without. */
  remappable: string[];
}

export interface ManifestExecutionGraph {
  modelId?: string;
  inference?: {
    execution?: {
      kernels?: Record<string, { kernel: string; entry?: string; constants?: Record<string, unknown> }>;
    } | null;
  } | null;
}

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
  manifest?: ManifestExecutionGraph | null;
  kernelPath?: import('../config/schema/execution/kernel-path.schema.js').KernelPathSchema | null;
  modelConfig?: { numLayers?: number | null; layerTypes?: readonly string[] | null } | null;
  layerRange?: readonly number[] | null;
  hasEmbedding?: boolean;
  hasLmHead?: boolean;
}

/** Reads no device. Null when the manifest declares no execution graph. `kernelPathPolicy` overrides the runtime default. */
export declare function describeManifestGpuNeeds(
  manifest: ManifestExecutionGraph | null | undefined,
  options?: { kernelPathPolicy?: Record<string, unknown> | null }
): ManifestGpuNeeds | null;

/** Reads no device. Summarizes subgroup partition-lane and exact-size constraints for a resolved kernelPath or manifest graph. */
export declare function describeSubgroupRequirements(
  options?: DescribeSubgroupRequirementsOptions
): SubgroupRequirementsSummary;
