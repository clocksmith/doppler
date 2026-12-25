import { cloneGraph, deriveKernelEntry, deriveKernelKey } from './dtype.js';

const PREFILL_ATTENTION_PAIRS = new Map([
  ['attention_streaming_f16kv.wgsl', 'attention_small_f16kv.wgsl'],
  ['attention_small_f16kv.wgsl', 'attention_streaming_f16kv.wgsl'],
  ['attention_streaming_f16.wgsl', 'attention_small_f16.wgsl'],
  ['attention_small_f16.wgsl', 'attention_streaming_f16.wgsl'],
]);

/** @param {Parameters<typeof import('../execution-graph-transforms.js').swapPrefillAttention>[0]} graph
 * @param {string} kernelKey */
function graphUsesKernelKeyInPrefill(graph, kernelKey) {
  for (const entry of graph.prefill || []) {
    if (Array.isArray(entry)) {
      if (entry[1] === kernelKey) {
        return true;
      }
      continue;
    }
    if (!entry || typeof entry !== 'object' || !Array.isArray(entry.steps)) {
      continue;
    }
    for (const step of entry.steps) {
      if (Array.isArray(step) && step[1] === kernelKey) {
        return true;
      }
    }
  }
  return false;
}

/*
 * Swap prefill attention kernel between streaming and small variants.
 *
 * The `opts` parameter specifies the direction:
 *   { from: 'attention_streaming_f16kv.wgsl', to: 'attention_small_f16kv.wgsl' }
 *
 * If `from`/`to` are not provided, uses the bidirectional pair map.
 * Returns null if no matching prefill attention kernel is found.
 *
 */
/** @type {typeof import('../execution-graph-transforms.js').swapPrefillAttention} */
export function swapPrefillAttention(graph, ctx, opts) {
  const from = opts?.from;
  const to = opts?.to;

  const result = cloneGraph(graph);
  let changed = false;

  for (const [key, entry] of Object.entries(result.kernels)) {
    let target;

    if (from && to) {
      // Explicit direction: only swap if the kernel matches `from`
      if (entry.kernel === from) {
        target = to;
      }
    } else {
      // Bidirectional: use pair map
      target = PREFILL_ATTENTION_PAIRS.get(entry.kernel);
    }

    if (target !== undefined) {
      const usedInPrefill = graphUsesKernelKeyInPrefill(graph, key);
      if (usedInPrefill) {
        result.kernels[key] = deriveKernelEntry(entry, target, entry.entry);
        changed = true;
      }
    }
  }

  return changed ? result : null;
}

// =============================================================================
// Transform: useHead256PrefillAttention
// =============================================================================

/*
 * Promote small-tile prefill attention onto the fixed 256-dim shared-block kernel.
 *
 */
/** @type {typeof import('../execution-graph-transforms.js').useHead256SmallPrefillAttention} */
export function useHead256SmallPrefillAttention(graph, ctx) {
  return swapPrefillAttention(graph, ctx, {
    from: 'attention_small_f16kv.wgsl',
    to: 'attention_head256_f16kv.wgsl',
  });
}

/*
 * Promote prefill attention onto the fixed 256-dim shared-block kernel.
 *
 */
/** @type {typeof import('../execution-graph-transforms.js').useHead256PrefillAttention} */
export function useHead256PrefillAttention(graph, ctx) {
  let current = graph;
  let changed = false;

  const smallRemap = useHead256SmallPrefillAttention(current, ctx);
  if (smallRemap) {
    current = smallRemap;
    changed = true;
  }

  const streamingRemap = swapPrefillAttention(current, ctx, {
    from: 'attention_streaming_f16kv.wgsl',
    to: 'attention_head256_f16kv.wgsl',
  });
  if (streamingRemap) {
    current = streamingRemap;
    changed = true;
  }

  return changed ? current : null;
}

/**
 * Point the steps of one phase at a replacement kernel. Steps of other phases that share
 * the original kernel key keep it.
 * @typedef {Parameters<typeof import('../execution-graph-transforms.js').swapPrefillAttention>[0]} Graph
 * @param {Graph} graph
 * @param {'prefill' | 'decode' | 'postLayer'} phase
 * @param {string} suffix
 * @param {(entry: Graph['kernels'][string]) => Graph['kernels'][string] | null} derive
 */
function replacePhaseKernels(graph, phase, suffix, derive) {
  const result = cloneGraph(graph);
  const replacements = new Map();
  /** @param {any[] | undefined} entries */
  const visit = (entries) => {
    for (const entry of entries ?? []) {
      if (!Array.isArray(entry)) { visit(entry?.steps); continue; }
      const key = entry[1];
      if (!replacements.has(key)) {
        const derived = result.kernels[key] ? derive(result.kernels[key]) : null;
        const next = derived ? deriveKernelKey(result.kernels, key, suffix) : null;
        if (derived) result.kernels[next] = derived;
        replacements.set(key, next);
      }
      if (replacements.get(key)) entry[1] = replacements.get(key);
    }
  };
  visit(result[phase]);
  return [...replacements.values()].some(Boolean) ? result : null;
}

const LANES_PREFILL_SOURCES = new Set([
  'attention_streaming_f16kv.wgsl', 'attention_small_f16kv.wgsl',
  'attention_head128_f16kv.wgsl', 'attention_head256_f16kv.wgsl',
]);

const LANES_PREFILL_KERNELS = new Map([
  [64, 'attention_prefill_lanes_head64_f16kv.wgsl'],
  [128, 'attention_prefill_lanes_f16kv.wgsl'],
  [256, 'attention_prefill_lanes_f16kv.wgsl'],
]);

/** @type {typeof import('../execution-graph-transforms.js').useLanesPrefillAttention} */
export function useLanesPrefillAttention(graph, ctx) {
  const kernel = typeof ctx.headDim === 'number' ? LANES_PREFILL_KERNELS.get(ctx.headDim) : null;
  if (!kernel) return null;
  return replacePhaseKernels(graph, 'prefill', '_lanes', entry => (LANES_PREFILL_SOURCES.has(entry.kernel)
    ? deriveKernelEntry(entry, kernel, 'main', { HEAD_DIM: ctx.headDim })
    : null));
}

/** @type {typeof import('../execution-graph-transforms.js').useLanesDecodeAttention} */
export function useLanesDecodeAttention(graph, ctx) {
  if (ctx.headDim !== 64) return null;
  return replacePhaseKernels(graph, 'decode', '_lanes', entry => (entry.kernel === 'attention_decode_online_f16kv.wgsl'
    ? deriveKernelEntry(entry, 'attention_decode_lanes_f16kv.wgsl', 'main', { HEAD_DIM: ctx.headDim })
    : null));
}

/** @type {typeof import('../execution-graph-transforms.js').useF16ProductPrefillProjections} */
export function useF16ProductPrefillProjections(graph, _ctx) {
  return replacePhaseKernels(graph, 'prefill', '_f16_products', entry => (entry.kernel === 'fused_matmul_q4_widetile.wgsl'
    ? deriveKernelEntry(entry, 'fused_matmul_q4_widetile_f16_products.wgsl', 'main', null)
    : null));
}

/** @type {typeof import('../execution-graph-transforms.js').useF16ProductDecodeProjections} */
export function useF16ProductDecodeProjections(graph, _ctx) {
  /** @param {Graph['kernels'][string]} entry */
  const derive = entry => (entry.kernel === 'fused_matmul_q4.wgsl' && entry.entry === 'main_gemv'
    ? deriveKernelEntry(entry, 'fused_matmul_q4_gemv_f16_products.wgsl', 'main', null)
    : null);
  const layers = replacePhaseKernels(graph, 'decode', '_f16_products', derive);
  return replacePhaseKernels(layers ?? graph, 'postLayer', '_f16_products', derive) ?? layers;
}
