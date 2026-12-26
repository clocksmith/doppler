import { widenToF32CorrectnessFallback } from './execution-graph/correctness-fallback.js';
export { widenToF32CorrectnessFallback } from './execution-graph/correctness-fallback.js';
import { useF16ProductDecodeProjections, useF16ProductPrefillProjections, useHead256SmallPrefillAttention, useLanesDecodeAttention, useLanesPrefillAttention } from './execution-graph/prefill-attention.js';
export { swapPrefillAttention, useF16ProductDecodeProjections, useF16ProductPrefillProjections, useHead256SmallPrefillAttention, useLanesDecodeAttention, useLanesPrefillAttention } from './execution-graph/prefill-attention.js';
import { widenAttentionKvToF32 } from './execution-graph/kv-storage.js';
export { widenAttentionKvToF32 } from './execution-graph/kv-storage.js';
import { F16_TO_F32_ACTIVATION_MAP, KERNEL_FILE_PRECISION_PATCHES, narrowToF16Activations, useQwen36F16Activations, useQwenF16PrimaryMatmuls } from './execution-graph/dtype.js';
import { useGemma4Int4PleAf16Activations, useGemma4Int4PleSelectiveF16Decode, useGemma4TextF16ActivationsForLane } from './execution-graph/fusion.js';
import { removeSubgroups, widenToF32Activations } from './execution-graph/validation.js';
export { removeSubgroups, widenToF32Activations } from './execution-graph/validation.js';
export { useGemma4Int4PleAf16Activations, useGemma4Int4PleSelectiveF16Decode } from './execution-graph/fusion.js';
export { narrowToF16Activations, useQwen36F16Activations, useQwenF16PrimaryMatmuls } from './execution-graph/dtype.js';
// =============================================================================
// Execution Graph Transforms
// =============================================================================
//
// Pure functions that take an execution-v1 graph (as stamped in the manifest)
// and return a modified copy. Replaces the kernel path registry system.
//
// Each transform: (graph, ctx) => newGraph | null
// Returns null if not applicable (no-op).
// Must be pure — no mutation, return new objects.

// =============================================================================
// Helpers
// =============================================================================

/** @type {typeof import('./execution-graph-transforms.js').getKernelFilePrecisionPatch} */
export function getKernelFilePrecisionPatch(kernel) {
  return KERNEL_FILE_PRECISION_PATCHES.get(kernel) ?? null;
}

/** @type {typeof import('./execution-graph-transforms.js').resolveF16ToF32ActivationKernel} */
export function resolveF16ToF32ActivationKernel(kernel) {
  return F16_TO_F32_ACTIVATION_MAP.get(kernel) ?? null;
}

// =============================================================================
// Transform: useGemma4TextF16Activations
// =============================================================================

/** @type {typeof import('./execution-graph-transforms.js').useGemma4TextF16Activations} */
export function useGemma4TextF16Activations(graph, ctx) {
  return useGemma4TextF16ActivationsForLane(graph, ctx, { stableTextBoundary: false });
}

/** @type {typeof import('./execution-graph-transforms.js').useGemma412BTextF16Activations} */
export function useGemma412BTextF16Activations(graph, ctx) {
  return useGemma4TextF16ActivationsForLane(graph, ctx, { stableTextBoundary: true });
}

/** @type {typeof import('./execution-graph-transforms.js').useGemma431BTextF16Activations} */
export function useGemma431BTextF16Activations(graph, ctx) {
  return useGemma4TextF16Activations(graph, ctx);
}

// =============================================================================
// Composition
// =============================================================================

/*
 * Compose multiple transforms into a single transform function.
 *
 * Each transform is applied sequentially. If a transform returns null
 * (not applicable), the graph passes through unchanged.
 *
 */
/** @type {typeof import('./execution-graph-transforms.js').composeTransforms} */
export function composeTransforms(...transforms) {
  return (graph, ctx) => {
    let current = graph;
    for (const transform of transforms) {
      const result = transform(current, ctx);
      if (result !== null && result !== undefined) {
        current = result;
      }
    }
    return current;
  };
}

// Session-only capability transform marker. The execution-v1 compiler applies
// the matching runtime session patch; the graph itself is intentionally stable.
export function disableRetainQ4KMaterialization() {
  return null;
}

// Session-only: keep linear-attention state in registers during prefill, which selects
// the 32-lane recurrent kernel where the GPU supports it.
export function useSubgroupLinearAttentionPrefill() {
  return null;
}

/*
 * Fail-closed sentinel transform. A capability rule installs this when the
 * matched (modelId, runtime profile) combination is contradictory — for
 * example, an af32 manifest variant paired with a runtime profile that
 * demands f16 activations. The matcher reaches this transform only when the
 * earlier manifest-binding gate has been bypassed; throwing here keeps the
 * lane-confusion door shut at the capability layer too.
 *
 */
/** @type {typeof import('./execution-graph-transforms.js').failClosedLaneMismatch} */
export function failClosedLaneMismatch(_graph, ctx) {
  const modelId = ctx?.modelId ?? 'unknown';
  const activationDtype = ctx?.activationDtype ?? 'unknown';
  throw new Error(
    `Capability resolver: lane mismatch for "${modelId}" (activationDtype=${activationDtype}). ` +
    'The manifest variant tag is the lane identity — load the manifest variant ' +
    'whose compute lane matches the runtime profile.'
  );
}

// =============================================================================
// Registry
// =============================================================================

export const TRANSFORMS = Object.freeze({
  narrowToF16Activations,
  removeSubgroups,
  widenToF32Activations,
  widenToF32CorrectnessFallback,
  widenAttentionKvToF32,
  useHead256SmallPrefillAttention,
  useLanesPrefillAttention,
  useLanesDecodeAttention,
  useF16ProductDecodeProjections,
  useF16ProductPrefillProjections,
  disableRetainQ4KMaterialization,
  useSubgroupLinearAttentionPrefill,
  useQwenF16PrimaryMatmuls,
  useQwen36F16Activations,
  useGemma4Int4PleSelectiveF16Decode,
  useGemma412BTextF16Activations,
  useGemma431BTextF16Activations,
  useGemma4Int4PleAf16Activations,
  failClosedLaneMismatch,
});
