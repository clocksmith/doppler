/**
 * Execution Graph Transforms
 *
 * Pure functions that transform execution-v1 graphs based on GPU
 * capabilities and platform constraints. Each transform either returns
 * a modified graph or null when not applicable.
 *
 * @module config/transforms/execution-graph-transforms
 */

/**
 * Context passed to all execution graph transforms.
 */
export interface TransformContext {
  capabilities: {
    hasSubgroups: boolean;
    hasF16: boolean;
    hasSubgroupsF16: boolean;
    maxWorkgroupStorageSize?: number;
  };
  platform: {
    id: string;
    vendor: string;
    architecture: string;
  };
  activationDtype: 'f16' | 'f32';
  mathDtype?: 'f16' | 'f32' | null;
  accumDtype?: 'f16' | 'f32' | null;
  kvDtype: 'f16' | 'f32';
  headDim?: number | null;
  modelId?: string;
  layerTypes?: string[] | null;
}

export interface ExecutionKernelPrecision {
  activationDtype?: 'f16' | 'f32';
  kvDtype?: 'f16' | 'f32';
  inputDtype?: 'f16' | 'f32';
  outputDtype?: 'f16' | 'f32';
}

export declare function getKernelFilePrecisionPatch(
  kernel: string
): Pick<ExecutionKernelPrecision, 'inputDtype' | 'outputDtype'> | null;

export declare function resolveF16ToF32ActivationKernel(kernel: string): string | null;

/**
 * An execution graph kernel entry from manifest.inference.execution.kernels.
 */
export interface ExecutionKernelEntry {
  kernel: string;
  entry: string;
  digest: string | null;
  constants?: Record<string, unknown>;
  precision?: ExecutionKernelPrecision;
}

export interface ExecutionGraphLayerGroup {
  layers: number[];
  steps: unknown[][];
}

export type ExecutionGraphLayerEntry = unknown[] | ExecutionGraphLayerGroup;

/**
 * The execution-v1 graph structure from manifest.inference.execution.
 */
export interface ExecutionGraph {
  kernels: Record<string, ExecutionKernelEntry>;
  preLayer: unknown[][];
  decode: ExecutionGraphLayerEntry[];
  prefill: ExecutionGraphLayerEntry[];
  postLayer: unknown[][];
  policies?: Record<string, unknown>;
}

/**
 * A pure function that transforms an execution graph.
 * Returns the modified graph, or null if the transform is not applicable.
 */
export type ExecutionGraphTransform = (graph: ExecutionGraph, ctx: TransformContext) => ExecutionGraph | null;

/**
 * Remove subgroup-dependent kernels from the execution graph,
 * replacing with scalar/tiled equivalents.
 */
export declare function removeSubgroups(graph: ExecutionGraph, ctx: TransformContext): ExecutionGraph | null;

/**
 * Widen all f16-activation kernels to f32 equivalents.
 * Returns null if the graph uses fused f16 FFN (not transformable).
 */
export declare function widenToF32Activations(graph: ExecutionGraph, ctx: TransformContext): ExecutionGraph | null;

/**
 * Fail-closed sentinel transform installed by capability rules when the
 * (modelId, runtime profile) combination is contradictory (e.g., af32
 * manifest variant paired with a runtime profile demanding f16 activations).
 * Throws when invoked.
 */
export declare function failClosedLaneMismatch(graph: ExecutionGraph, ctx: TransformContext): never;

/**
 * Fail-closed sentinel transform installed by capability rules when a model
 * lane is explicitly unsupported on the resolved platform.
 * Throws when invoked.
 */

/**
 * Swap prefill attention kernel between streaming and small-tile variants.
 */
export declare function swapPrefillAttention(
  graph: ExecutionGraph,
  ctx: TransformContext,
  options: { from: string; to: string }
): ExecutionGraph | null;

/** Use one 32-lane subgroup per query for F32-query, F16-KV prefill attention with 64-, 128- or 256-wide heads. */
export declare function useLanesPrefillAttention(graph: ExecutionGraph, ctx: TransformContext): ExecutionGraph | null;

/** Share one head's keys between eight 32-lane subgroups for F32-query, F16-KV decode attention with 64-wide heads. */
export declare function useLanesDecodeAttention(graph: ExecutionGraph, ctx: TransformContext): ExecutionGraph | null;

/** Use F16 four-term products with F32 totals for F32 Q4_K prefill projections. */
export declare function useF16ProductDecodeProjections(graph: ExecutionGraph, ctx: TransformContext): ExecutionGraph | null;
export declare function useF16ProductPrefillProjections(graph: ExecutionGraph, ctx: TransformContext): ExecutionGraph | null;

/**
 * Replace eligible small-tile prefill f16kv attention kernels with the fixed
 * 256-dim shared-block variant.
 */
export declare function useHead256SmallPrefillAttention(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Replace eligible prefill f16kv attention kernels with the fixed 256-dim
 * shared-block variant when the graph is eligible.
 */
export declare function useHead256PrefillAttention(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Replace projection matmul kernels with f32-weight variants for numeric debugging.
 */
export declare function widenProjectionWeightsToF32(graph: ExecutionGraph, ctx: TransformContext): ExecutionGraph | null;

/**
 * Replace dense Q4K prefill projections with explicit Q4-native prefill kernels
 * when the graph already exposes a compatible fused Q4 decode kernel.
 */
export declare function remapDenseQ4KPrefillToQ4Native(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Replace fused Q4K prefill projections with dense tiled matmul kernels while
 * leaving decode unchanged.
 */
export declare function remapQ4KPrefillToDense(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Mark Qwen linear-attention decode q/o projections as f16 for targeted
 * Apple/WebGPU decode throughput work while keeping full-attention layers on
 * the manifest-owned f32 activation contract.
 */
export declare function useLinearDecodeProjectionF16(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Replace fused Q4K decode projection kernels with GEMV subgroup variants.
 * On pre-dequantized f16 weights the GEMV path is ~2.3x faster than the fused
 * Q4K kernel for M=1 decode.
 */
export declare function remapQ4KDecodeToGemv(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Replace ONLY attention-projection decode kernels (q/k/v/o_proj) with GEMV
 * subgroup variants, leaving FFN projections as fused Q4K.
 *
 * Diagnostic transform for isolating GEMV correctness regressions between the
 * attention and FFN decode paths.
 */
export declare function remapQ4KDecodeAttentionToGemv(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Replace ONLY attention-projection decode kernels (q/k/v/o_proj) with the
 * optimised fused Q4K GEMV variant (main_gemv). Combines shared-A cooperative
 * loading with fast nibble extraction for maximum M=1 throughput while
 * preserving full Q4K dequant precision (no f16 weight materialization).
 *
 * Production fix for the f16-precision-loss regression in the attention path.
 */
export declare function remapQ4KDecodeAttentionToFusedQ4KGemv(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Replace ONLY FFN-projection decode kernels (gate/up/down_proj) with GEMV
 * subgroup variants, leaving attention projections as fused Q4K.
 *
 * Diagnostic complement to `remapQ4KDecodeAttentionToGemv` for isolating
 * GEMV correctness regressions to the FFN decode path.
 */
export declare function remapQ4KDecodeFFNToGemv(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Narrow selected Qwen decode FFN + lm_head matmuls onto explicit f16 kernels
 * while keeping the manifest-owned activation contract intact.
 */
export declare function useQwenDecodeF16Matmuls(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Narrow Gemma 4 E2B INT4 PLE decode Q/K/V and online attention onto explicit
 * f16 kernels while keeping prefill on the manifest-owned f32/f16kv contract.
 */
export declare function useGemma4Int4PleSelectiveF16Decode(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Promote Qwen 3.6 27B Q4K onto the all-f16 activation lane.
 */
export declare function useQwen36F16Activations(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Promote Gemma 4 E2B INT4-PLE Q4K onto the all-f16 activation lane.
 */
export declare function useGemma4Int4PleAf16Activations(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Promote Gemma 4 text Q4K onto the experimental f16 lane using matching f16
 * Q4 projection and utility kernels, with explicit f32-Q/f16-KV prefill/decode
 * attention boundaries and the source graph's stable post-layer tail where
 * required by the model variant.
 */
export declare function useGemma4TextF16Activations(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Promote Gemma 4 12B text Q4K onto its f16-residual lane while preserving
 * the explicit stable f32-Q/f16-KV attention boundaries and post-layer tail.
 */
export declare function useGemma412BTextF16Activations(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Promote Gemma 4 31B text Q4K onto the experimental all-f16 lane using
 * matching f16 Q4 projection, attention, utility, lm_head, and sampling kernels.
 */
export declare function useGemma431BTextF16Activations(
  graph: ExecutionGraph,
  ctx: TransformContext
): ExecutionGraph | null;

/**
 * Compose multiple transforms into a single transform.
 * Applies left-to-right, skipping transforms that return null.
 */
export declare function composeTransforms(...transforms: ExecutionGraphTransform[]): ExecutionGraphTransform;

/**
 * Registry mapping transform names to functions.
 */
export declare const TRANSFORMS: Record<string, ExecutionGraphTransform>;

/** F16→F32 correctness fallback when the target's f16 kernel is absent. */
export declare const widenToF32CorrectnessFallback: ExecutionGraphTransform;
export declare const widenAttentionKvToF32: ExecutionGraphTransform;

/** Narrow pipeline activations from F32 back to F16 where safe. */
export declare const narrowToF16Activations: ExecutionGraphTransform;

/** Qwen-specific: force primary matmul variants to F16. */
export declare const useQwenF16PrimaryMatmuls: ExecutionGraphTransform;

/** Gemma4 INT4 PLE: selective decode-only F16 probe lane. */
export declare const useGemma4Int4PleSelectiveF16Decode: ExecutionGraphTransform;

/** Gemma 4 text: experimental end-to-end F16 activation lane. */
export declare const useGemma4TextF16Activations: ExecutionGraphTransform;

/** Gemma 4 12B text: f16-residual lane with stable f32-Q/f16-KV islands. */
export declare const useGemma412BTextF16Activations: ExecutionGraphTransform;

/** Gemma 4 31B text: experimental end-to-end F16 activation lane. */
export declare const useGemma431BTextF16Activations: ExecutionGraphTransform;

/** Drop the retain-Q4K materialization flag (used by perf investigations). */
export declare const disableRetainQ4KMaterialization: ExecutionGraphTransform;
export declare const useSubgroupLinearAttentionPrefill: ExecutionGraphTransform;
