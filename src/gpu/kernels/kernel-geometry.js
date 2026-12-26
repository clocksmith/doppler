import { GPU_LIMITS, WORKGROUP_SIZES } from './constants.js';

// Strict geometry validation at kernel boundaries. Kernels receive integers
// their callers already resolved; coercion of strings or fractional values
// belongs to import and CLI normalizers, never here, so every kernel rejects
// 1.9 and "4" the same way.

/**
 * @param {string} context
 * @param {string} label
 * @param {string} expectation
 * @param {unknown} value
 */
function describe(context, label, expectation, value) {
  const got = `got ${typeof value === 'string' ? JSON.stringify(value) : String(value)}`;
  return context
    ? `${context} requires ${label} to be ${expectation}; ${got}.`
    : `${label} must be ${expectation}; ${got}.`;
}

/**
 * @param {unknown} value
 * @param {string} label
 * @param {string} [context]
 * @returns {number}
 */
export function requirePositiveInteger(value, label, context = '') {
  if (typeof value !== 'number' || !Number.isInteger(value) || value <= 0) {
    throw new Error(describe(context, label, 'a positive integer', value));
  }
  return value;
}

/**
 * @param {unknown} value
 * @param {string} label
 * @param {string} [context]
 * @returns {number}
 */
export function requireNonNegativeInteger(value, label, context = '') {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
    throw new Error(describe(context, label, 'a non-negative integer', value));
  }
  return value;
}

/** @type {import('./kernel-geometry.js').assertSubgroupPartition} */
export function assertSubgroupPartition(lanes, info) {
  const min = info?.subgroupMinSize, max = info?.subgroupMaxSize;
  if (!Number.isSafeInteger(lanes) || lanes < 1 || (lanes & (lanes - 1)) !== 0) {
    throw new Error('Subgroup partition lanes must be a positive power of two.');
  }
  if (typeof min !== 'number' || typeof max !== 'number' || !Number.isSafeInteger(min)
      || !Number.isSafeInteger(max) || min < lanes || max < min || min % lanes !== 0 || max % lanes !== 0) {
    throw new Error(`Kernel requires subgroup partitions of ${lanes} lanes; adapter range ${min}..${max} is unsupported or unavailable.`);
  }
}

/** @type {import('./kernel-geometry.js').fixedSubgroupSize} */
export function fixedSubgroupSize(info) {
  const size = info?.subgroupMinSize;
  return typeof size === 'number' && size === info?.subgroupMaxSize ? size : null;
}

/** @type {import('./kernel-geometry.js').supportsNumberedSubgroups} */
export function supportsNumberedSubgroups(capabilities, lanes) {
  return capabilities?.hasSubgroups === true && fixedSubgroupSize(capabilities.adapterInfo) === lanes
    && capabilities.wgslLanguageFeatures?.includes('subgroup_id') === true;
}

/** @type {typeof import('./kernel-geometry.js').planSplitQKVDispatch} */
export function planSplitQKVDispatch(totalElements) {
  if (!Number.isSafeInteger(totalElements) || totalElements <= 0) {
    throw new Error(`split_qkv requires a positive safe integer element count, got ${totalElements}.`);
  }
  const workgroups = Math.ceil(totalElements / WORKGROUP_SIZES.DEFAULT);
  const x = Math.min(workgroups, GPU_LIMITS.MAX_WORKGROUPS);
  const y = Math.ceil(workgroups / x);
  if (y > GPU_LIMITS.MAX_WORKGROUPS) {
    throw new Error(
      `split_qkv requires ${workgroups} workgroups, exceeding the two-axis WebGPU capacity.`
    );
  }
  return [x, y, 1];
}

const ROPE_PRECOMPUTE_WORKGROUP_SIZE = 256;

/** @type {typeof import('./kernel-geometry.js').planRoPEPrecomputeDispatch} */
export function planRoPEPrecomputeDispatch(device, count) {
  if (!Number.isSafeInteger(count) || count <= 0) {
    throw new Error(`[RoPE] frequency element count must be a positive safe integer; got "${count}".`);
  }
  const declaredLimit = device?.limits?.maxComputeWorkgroupsPerDimension;
  const maxPerDimension = typeof declaredLimit === 'number' && Number.isFinite(declaredLimit) && declaredLimit > 0
    ? Math.floor(declaredLimit)
    : 65535;
  const totalWorkgroups = Math.ceil(count / ROPE_PRECOMPUTE_WORKGROUP_SIZE);
  const y = Math.ceil(totalWorkgroups / maxPerDimension);
  if (y > maxPerDimension) {
    throw new Error(
      `[RoPE] frequency precompute requires ${totalWorkgroups} workgroups, exceeding ` +
      `the device's ${maxPerDimension} x ${maxPerDimension} dispatch capacity.`
    );
  }
  const x = Math.ceil(totalWorkgroups / y);
  return {
    dispatchStride: x * ROPE_PRECOMPUTE_WORKGROUP_SIZE,
    workgroups: [x, y, 1],
  };
}

/** @type {typeof import('./kernel-geometry.js').spreadWorkgroups} */
export function spreadWorkgroups(workgroups) {
  const limit = GPU_LIMITS.MAX_WORKGROUPS;
  return workgroups <= limit ? [workgroups, 1, 1] : [limit, Math.ceil(workgroups / limit), 1];
}

// Splits a long run into strides that fit one dispatch.
/** @type {typeof import('./kernel-geometry.js').planStridedDispatch} */
export function planStridedDispatch(target, count) {
  const limit = target?.device?.limits?.maxComputeWorkgroupsPerDimension;
  const maxPerDim = typeof limit === 'number' && Number.isFinite(limit) ? limit : 65535;
  const dispatchStride = Math.min(count, maxPerDim * WORKGROUP_SIZES.DEFAULT);
  return { dispatchStride, workgroups: [Math.ceil(dispatchStride / WORKGROUP_SIZES.DEFAULT), 1, 1] };
}

/** @type {typeof import('./kernel-geometry.js').assertQKVSizes} */
export function assertQKVSizes(kernel, options) {
  const { qSize, kSize, vSize, numHeads, numKVHeads, headDim } = options;
  if (qSize !== numHeads * headDim) {
    throw new Error(`${kernel} qSize mismatch: got ${qSize}, expected ${numHeads * headDim}.`);
  }
  if (kSize !== numKVHeads * headDim) {
    throw new Error(`${kernel} kSize mismatch: got ${kSize}, expected ${numKVHeads * headDim}.`);
  }
  if (vSize !== numKVHeads * headDim) {
    throw new Error(`${kernel} vSize mismatch: got ${vSize}, expected ${numKVHeads * headDim}.`);
  }
}
