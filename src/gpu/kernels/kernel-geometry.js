import { GPU_LIMITS, WORKGROUP_SIZES } from './constants.js';
import { getKernelConfigs } from '../../config/kernel-registry-contract.js';
import { getKernelPathStepConfig, getLayerSteps } from '../../config/kernel-path-loader.js';
import { isConvLayerType, isLinearLayerType } from '../../config/schema/execution/execution-schedule.schema.js';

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

/** @type {import('./kernel-geometry.js').supportsSubgroupPartitions} */
export function supportsSubgroupPartitions(capabilities, lanes) {
  if (capabilities?.hasSubgroups !== true
      || capabilities.wgslLanguageFeatures?.includes('subgroup_id') !== true) {
    return false;
  }
  const min = capabilities.adapterInfo?.subgroupMinSize;
  const max = capabilities.adapterInfo?.subgroupMaxSize;
  return Number.isSafeInteger(lanes) && lanes >= 1 && (lanes & (lanes - 1)) === 0
    && typeof min === 'number' && typeof max === 'number'
    && Number.isSafeInteger(min) && Number.isSafeInteger(max)
    && min >= lanes && max >= min && min % lanes === 0 && max % lanes === 0;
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

/** @param {unknown} kernel */
function normalizeKernelFile(kernel) {
  const normalized = String(kernel ?? '').trim();
  if (!normalized) return '';
  const parts = normalized.split('/');
  return parts[parts.length - 1] ?? normalized;
}

/** @type {WeakMap<object, Map<string, Array<{ op: string, config: import('../../config/kernel-registry-contract.js').KernelConfig }>>>} */
const variantsByShaderCache = new WeakMap();

/** @param {ReturnType<typeof getKernelConfigs>} configs */
function indexVariantsByShader(configs) {
  let index = variantsByShaderCache.get(configs);
  if (index) return index;
  index = new Map();
  for (const [op, variants] of Object.entries(configs)) {
    for (const config of Object.values(variants)) {
      const shaderFile = normalizeKernelFile(config.shaderFile);
      if (!shaderFile) continue;
      const key = `${shaderFile}#${config.entryPoint}`;
      const list = index.get(key) ?? [];
      list.push({ op, config });
      index.set(key, list);
    }
  }
  variantsByShaderCache.set(configs, index);
  return index;
}

/** Mirrors execution/layer.js mixer routing: conv and linear_attention bypass attention;
 * all other layer types (including full_attention, sliding_attention, and moe) run attention.
 * @param {string | undefined} layerType @param {string} stepOp @param {string[]} matchingRegOps */
function isStepApplicableToLayerType(layerType, stepOp, matchingRegOps) {
  if (typeof layerType !== 'string' || layerType.trim().length === 0) return true;
  const isAttentionStep = stepOp === 'attention' || (matchingRegOps.length > 0 && matchingRegOps.every((op) => op === 'attention'));
  const isLinearStep = stepOp === 'gated_delta_recurrent' || stepOp === 'linear_attention'
    || (matchingRegOps.length > 0 && matchingRegOps.every((op) => op === 'gated_delta_recurrent'));
  if (isAttentionStep && (isLinearLayerType(layerType) || isConvLayerType(layerType))) {
    return false;
  }
  if (isLinearStep && !isLinearLayerType(layerType)) {
    return false;
  }
  return true;
}

/** Pure, device-free subgroup lane/size requirement summary for a resolved kernelPath (or manifest graph).
 * @type {typeof import('./kernel-geometry.js').describeSubgroupRequirements} */
export function describeSubgroupRequirements({
  manifest = null,
  kernelPath = null,
  modelConfig = null,
  layerRange = null,
  hasEmbedding = true,
  hasLmHead = true,
} = {}) {
  const configs = getKernelConfigs();
  const byShader = indexVariantsByShader(configs);
  /** @type {Set<number>} */
  const lanesSet = new Set();
  /** @type {Set<number>} */
  const exactSet = new Set();
  /** @type {import('./kernel-geometry.js').SubgroupRequirementEntry[]} */
  const requirements = [];
  /** @type {import('./kernel-geometry.js').UnresolvedSubgroupStepEntry[]} */
  const unresolvedAmbiguousSteps = [];
  const seenReq = new Set();
  const seenUnresolved = new Set();

  /** @param {{ op?: string, kernel?: string, entry?: string, constants?: Record<string, unknown> }} step
   * @param {import('./kernel-geometry.js').SubgroupRequirementPhase} phase
   * @param {string | undefined} [layerType] */
  const inspectStep = (step, phase, layerType) => {
    if (!step || typeof step.kernel !== 'string') return;
    const kernel = normalizeKernelFile(step.kernel);
    if (!kernel) return;
    const entry = String(step.entry ?? 'main').trim() || 'main';
    const matches = byShader.get(`${kernel}#${entry}`);
    if (!matches || matches.length === 0) return;

    const matchingOps = [...new Set(matches.map((item) => item.op))];
    const stepOp = typeof step.op === 'string' && step.op.length > 0 ? step.op : matchingOps[0];
    if (!isStepApplicableToLayerType(layerType, stepOp, matchingOps)) return;

    const candidateOps = matchingOps.includes(stepOp) ? [stepOp] : matchingOps;
    const stepPhase = phase === 'prefill' || phase === 'decode' ? phase : null;
    const stepRef = {
      kernel,
      entry,
      constants: /** @type {Record<string, number | boolean> | undefined} */ (step.constants),
    };

    for (const regOp of candidateOps) {
      const resolved = getKernelPathStepConfig(regOp, stepRef, stepPhase);
      if (resolved) {
        const lanes = resolved.variantMetadata?.subgroupPartitionLanes ?? null;
        const exact = resolved.variantMetadata?.exactSubgroupSize ?? null;
        if (lanes == null && exact == null) return;
        const key = `${phase}:${stepOp}:${resolved.variant}:${lanes ?? ''}:${exact ?? ''}`;
        if (!seenReq.has(key)) {
          seenReq.add(key);
          if (lanes != null) lanesSet.add(lanes);
          if (exact != null) exactSet.add(exact);
          requirements.push(Object.freeze({
            op: stepOp,
            variant: resolved.variant,
            kernel,
            entry,
            phase,
            subgroupPartitionLanes: lanes,
            exactSubgroupSize: exact,
          }));
        }
        return;
      }
    }

    // Unresolved variant: distinguish portable kernels (zero subgroup metadata across all matches)
    // from unanimous subgroup constraints vs ambiguous multi-variant subgroup shaders.
    const opMatches = matches.filter((item) => candidateOps.includes(item.op));
    const pairs = new Map();
    const candidateLanes = new Set();
    const candidateExact = new Set();
    let hasAnyConstraint = false;
    for (const { config } of opMatches) {
      const lanes = config.variantMetadata?.subgroupPartitionLanes ?? null;
      const exact = config.variantMetadata?.exactSubgroupSize ?? null;
      if (lanes != null) {
        hasAnyConstraint = true;
        candidateLanes.add(lanes);
      }
      if (exact != null) {
        hasAnyConstraint = true;
        candidateExact.add(exact);
      }
      pairs.set(`${lanes ?? ''}:${exact ?? ''}`, { lanes, exact, variant: config.variant });
    }
    if (!hasAnyConstraint) return;
    if (pairs.size === 1) {
      const only = [...pairs.values()][0];
      const key = `${phase}:${stepOp}:${only.variant}:${only.lanes ?? ''}:${only.exact ?? ''}`;
      if (!seenReq.has(key)) {
        seenReq.add(key);
        if (only.lanes != null) lanesSet.add(only.lanes);
        if (only.exact != null) exactSet.add(only.exact);
        requirements.push(Object.freeze({
          op: stepOp,
          variant: only.variant,
          kernel,
          entry,
          phase,
          subgroupPartitionLanes: only.lanes,
          exactSubgroupSize: only.exact,
        }));
      }
      return;
    }
    const uKey = `${phase}:${stepOp}:${kernel}#${entry}`;
    if (!seenUnresolved.has(uKey)) {
      seenUnresolved.add(uKey);
      unresolvedAmbiguousSteps.push(Object.freeze({
        op: stepOp,
        kernel,
        entry,
        phase,
        candidatePartitionLanes: Object.freeze([...candidateLanes].sort((a, b) => a - b)),
        candidateExactSubgroupSizes: Object.freeze([...candidateExact].sort((a, b) => a - b)),
      }));
    }
  };

  if (kernelPath && typeof kernelPath === 'object') {
    const rawNumLayers = Number(modelConfig?.numLayers);
    const hasLayerCount = Number.isSafeInteger(rawNumLayers) && rawNumLayers > 0;
    const layerTypes = Array.isArray(modelConfig?.layerTypes) ? modelConfig.layerTypes : null;
    if (layerRange && (!Array.isArray(layerRange) || layerRange.length !== 2
      || !Number.isSafeInteger(layerRange[0]) || !Number.isSafeInteger(layerRange[1])
      || layerRange[0] < 0 || layerRange[1] < layerRange[0])) {
      throw new RangeError('describeSubgroupRequirements layerRange must be an inclusive [start, end] safe integer pair.');
    }
    if (hasLayerCount || layerRange) {
      const start = layerRange ? layerRange[0] : 0;
      const end = layerRange ? layerRange[1] : rawNumLayers - 1;
      for (let layer = start; layer <= end; layer += 1) {
        const layerType = layerTypes?.[layer];
        for (const phase of /** @type {const} */ (['prefill', 'decode'])) {
          for (const step of getLayerSteps(kernelPath, layer, phase)) {
            inspectStep(step, phase, layerType);
          }
        }
      }
    } else {
      for (const step of kernelPath.prefill?.steps ?? []) inspectStep(step, 'prefill');
      for (const step of kernelPath.decode?.steps ?? []) inspectStep(step, 'decode');
      for (const override of kernelPath.layerOverrides ?? []) {
        for (const step of override?.prefill?.steps ?? []) inspectStep(step, 'prefill');
        for (const step of override?.decode?.steps ?? []) inspectStep(step, 'decode');
        for (const step of override?.steps ?? []) {
          inspectStep(step, 'prefill');
          inspectStep(step, 'decode');
        }
      }
    }
    if (hasEmbedding) {
      for (const step of kernelPath.preLayer ?? []) inspectStep(step, 'preLayer');
    }
    if (hasLmHead) {
      for (const step of kernelPath.postLayer ?? []) inspectStep(step, 'postLayer');
      for (const step of kernelPath.sampling ?? []) inspectStep(step, 'sampling');
    }
  } else if (manifest?.inference?.execution?.kernels && typeof manifest.inference.execution.kernels === 'object') {
    for (const [nodeId, node] of Object.entries(manifest.inference.execution.kernels)) {
      if (node && typeof node === 'object') {
        inspectStep({ op: nodeId, kernel: node.kernel, entry: node.entry, constants: node.constants }, 'manifest');
      }
    }
  }

  return Object.freeze({
    subgroupPartitionLanes: Object.freeze([...lanesSet].sort((a, b) => a - b)),
    exactSubgroupSizes: Object.freeze([...exactSet].sort((a, b) => a - b)),
    requirements: Object.freeze(requirements),
    unresolvedAmbiguousSteps: Object.freeze(unresolvedAmbiguousSteps),
  });
}
