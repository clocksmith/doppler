export interface ManifestGpuNeeds {
  modelId: string | null;
  /** The WebGPU features the kernels named by the manifest's execution graph require, sorted. */
  required: string[];
  /** Those of `required` that this kernel path policy lets a capability transform do without. */
  remappable: string[];
}

export interface ManifestExecutionGraph {
  modelId?: string;
  inference?: { execution?: { kernels?: Record<string, { kernel: string; entry?: string }> } | null } | null;
}

/** Reads no device. Null when the manifest declares no execution graph. `kernelPathPolicy` overrides the runtime default. */
export declare function describeManifestGpuNeeds(
  manifest: ManifestExecutionGraph | null | undefined,
  options?: { kernelPathPolicy?: Record<string, unknown> | null }
): ManifestGpuNeeds | null;
