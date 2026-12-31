import { DEFAULT_ENTRY } from "./schema/execution/kernel-path.schema.js";
import { getKernelConfigs, getKernelRegistryIdentity } from './kernel-registry-contract.js';
import { DEFAULT_KERNEL_PATH_POLICY, mergeKernelPathPolicy } from './merge/kernel-path-policy.js';

const PATH_LOOKUP_CACHE = new WeakMap();
const STEP_BY_OP_CACHE = new WeakMap();
const NORMALIZED_KERNEL_FILE_CACHE = new Map();
const CONSTANTS_CACHE_KEYS = new WeakMap();
const KERNEL_VARIANT_CACHE = new Map();
const MAX_KERNEL_VARIANT_CACHE_ENTRIES = 512;

let lastLookupPath = null;
let lastLookupConfigs = null;
let lastLookupCache = null;

const makeRoleBucket = () => ({ flat: new Map(), byLayer: new Map() });
const makePhaseBuckets = () => ({ decode: makeRoleBucket(), prefill: makeRoleBucket() });
const makeLayerBuckets = () => ({ decode: { flat: undefined, byLayer: [] }, prefill: { flat: undefined, byLayer: [] } });
const hasLayerOverrides = (p) => Array.isArray(p?.layerOverrides) && p.layerOverrides.length > 0;
const isFastPhase = (ph) => ph === 'decode' || ph === 'prefill';
const isNonNegInt = (n) => Number.isInteger(n) && n >= 0;

function readRole(b, key, idx, ov) {
  if (!ov) return b.flat.get(key);
  const arr = b.byLayer.get(key);
  return arr ? arr[idx] : undefined;
}
function writeRole(b, key, idx, ov, val) {
  if (!ov) { b.flat.set(key, val); return val; }
  let arr = b.byLayer.get(key);
  if (!arr) { arr = []; b.byLayer.set(key, arr); }
  arr[idx] = val;
  return val;
}
function readLayer(b, idx, ov) { return ov ? b.byLayer[idx] : b.flat; }
function writeLayer(b, idx, ov, val) { if (ov) b.byLayer[idx] = val; else b.flat = val; return val; }

function getPathLookupCache(path) {
  if (!path || typeof path !== 'object') return null;
  const configs = getKernelConfigs();
  if (path === lastLookupPath && configs === lastLookupConfigs) return lastLookupCache;
  let registries = PATH_LOOKUP_CACHE.get(path);
  if (!registries) { registries = new WeakMap(); PATH_LOOKUP_CACHE.set(path, registries); }
  let cache = registries.get(configs);
  if (!cache) {
    cache = {
      attentionPrecision: new Map(),
      attentionVariant: new Map(),
      kernelSteps: null,
      layerSteps: new Map(), layerStepsFast: makeLayerBuckets(),
      matmulSteps: new Map(),
      matmulStepFast: { step: makePhaseBuckets(), precision: makePhaseBuckets() },
      matmulVariantFast: makePhaseBuckets(), matmulPrecisionFast: makePhaseBuckets(),
      rmsnormSpecFast: { layer: makePhaseBuckets(), preLayer: makePhaseBuckets(), postLayer: makePhaseBuckets() },
      stepPrecision: new Map(),
    };
    registries.set(configs, cache);
  }
  lastLookupPath = path; lastLookupConfigs = configs; lastLookupCache = cache;
  return cache;
}

function collectKernelPathStepArrays(path) {
  if (!path || typeof path !== 'object') return [];
  const arrays = [
    path.decode?.steps,
    path.prefill?.steps,
    path.preLayer,
    path.postLayer,
    path.sampling,
  ];
  for (const override of path.layerOverrides ?? []) {
    arrays.push(
      override?.steps,
      override?.decode?.steps,
      override?.prefill?.steps
    );
  }
  return arrays.filter(Array.isArray);
}

function invalidateKernelPathCache(path) {
  if (path && typeof path === 'object') {
    if (path === lastLookupPath) {
      lastLookupPath = null;
      lastLookupConfigs = null;
      lastLookupCache = null;
    }
    PATH_LOOKUP_CACHE.delete(path);
    for (const steps of collectKernelPathStepArrays(path)) {
      STEP_BY_OP_CACHE.delete(steps);
    }
  }
}

// =============================================================================
// Public API (registry removed — Phase 3)
// =============================================================================

export function getKernelPathActivationDtype(path) {
  if (!path?.activationDtype) return null;
  return path.activationDtype;
}

export function getKernelPathOutputDtype(path) {
  if (!path?.outputDtype) return null;
  return path.outputDtype;
}

export function getKernelPathKVDtype(path) {
  if (!path) return null;
  if (path.kvDtype) return path.kvDtype;
  if (path.activationDtype) return path.activationDtype;
  return null;
}

export function resolveKernelPath(ref) {
  if (typeof ref === 'string') {
    throw new Error(
      `String kernel path ids are no longer supported (registry removed). Got: "${ref}". ` +
      'Use an inline kernel path object or execution graph transforms instead.'
    );
  }
  return ref;
}

// =============================================================================
// Step Resolution
// =============================================================================

export function getLayerSteps(path, layerIndex, phase) {
  const cache = getPathLookupCache(path);
  const useFast = cache != null && isFastPhase(phase) && isNonNegInt(layerIndex);
  const ov = useFast && hasLayerOverrides(path);
  if (useFast) {
    const cached = readLayer(cache.layerStepsFast[phase], layerIndex, ov);
    if (cached !== undefined) return cached;
  } else if (cache) {
    const cacheKey = `${phase}:${layerIndex}`;
    if (cache.layerSteps.has(cacheKey)) return cache.layerSteps.get(cacheKey);
  }

  let steps = null;
  if (path.layerOverrides) {
    for (const override of path.layerOverrides) {
      if (override.layers.includes(layerIndex)) {
        const phaseSteps = phase === 'prefill' ? override.prefill?.steps : override.decode?.steps;
        steps = Array.isArray(phaseSteps) && phaseSteps.length > 0
          ? phaseSteps
          : (Array.isArray(override.steps) && override.steps.length > 0 ? override.steps : null);
        break;
      }
    }
  }
  if (steps === null) steps = (phase === 'prefill' && path.prefill ? path.prefill : path.decode).steps;
  if (useFast) return writeLayer(cache.layerStepsFast[phase], layerIndex, ov, steps);
  cache?.layerSteps.set(`${phase}:${layerIndex}`, steps);
  return steps;
}

export function validateKernelPath(path) {
  const errors = [];

  if (!path.id) errors.push('Missing path id');
  if (!path.name) errors.push('Missing path name');
  if (!path.activationDtype) errors.push('Missing activationDtype');
  if (!path.decode?.steps?.length) errors.push('Missing decode steps');

  const validateSteps = (steps, context) => {
    for (let i = 0; i < steps.length; i++) {
      const step = steps[i];
      if (!step.op) errors.push(`${context}[${i}]: missing op`);
      if (!step.kernel) errors.push(`${context}[${i}]: missing kernel`);
    }
  };

  if (path.decode?.steps) validateSteps(path.decode.steps, 'decode');
  if (path.prefill?.steps) validateSteps(path.prefill.steps, 'prefill');
  if (path.preLayer) validateSteps(path.preLayer, 'preLayer');
  if (path.postLayer) validateSteps(path.postLayer, 'postLayer');
  if (path.sampling) validateSteps(path.sampling, 'sampling');

  return errors;
}

// =============================================================================
// Kernel Path Variant Resolution
// =============================================================================

const MATMUL_STEP_ROLE_ALIASES = {
  q_proj: { section: 'layer', ops: ['q_proj'] },
  q_gate_proj: { section: 'layer', ops: ['q_gate_proj', 'q_proj'] },
  k_proj: { section: 'layer', ops: ['k_proj'] },
  v_proj: { section: 'layer', ops: ['v_proj'] },
  qkv_proj: { section: 'layer', ops: ['qkv_proj', 'q_proj'] },
  linear_qkv_proj: { section: 'layer', ops: ['linear_qkv_proj', 'qkv_proj', 'q_proj'] },
  linear_qkvz_proj: { section: 'layer', ops: ['linear_qkv_proj', 'qkv_proj', 'q_proj'] },
  linear_z_proj: { section: 'layer', ops: ['linear_z_proj', 'linear_qkv_proj', 'qkv_proj', 'q_proj'] },
  o_proj: { section: 'layer', ops: ['o_proj'] },
  linear_out_proj: { section: 'layer', ops: ['linear_out_proj', 'o_proj'] },
  ffn_gate: { section: 'layer', ops: ['ffn_gate', 'gate_proj'] },
  ffn_up: { section: 'layer', ops: ['ffn_up', 'up_proj'] },
  ffn_down: { section: 'layer', ops: ['ffn_down', 'down_proj'] },
  ffn_gate_up: { section: 'layer', ops: ['ffn_gate_up'] },
  lm_head: { section: 'postLayer', ops: ['lm_head'] },
  lm_head_prefill: { section: 'postLayer', ops: ['lm_head_prefill', 'lm_head'] },
  hc_mixer_down: { section: 'postLayer', ops: ['hc_mixer_down'] },
  hc_mixer_up: { section: 'postLayer', ops: ['hc_mixer_up'] },
};

const MATMUL_PRECISION_ROLE_ALIASES = {
  ...MATMUL_STEP_ROLE_ALIASES,
  linear_a_proj: { section: 'layer', ops: ['linear_a_proj', 'linear_qkv_proj', 'qkv_proj', 'q_proj'] },
  linear_b_proj: { section: 'layer', ops: ['linear_b_proj', 'linear_qkv_proj', 'qkv_proj', 'q_proj'] },
};
const FUSED_FFN_PRECISION_FALLBACK_ROLES = new Set([
  'ffn_gate',
  'ffn_up',
  'ffn_down',
  'ffn_gate_up',
]);

function normalizeKernelFile(kernel) {
  const cached = NORMALIZED_KERNEL_FILE_CACHE.get(kernel);
  if (cached !== undefined) return cached;
  const trimmed = kernel.trim();
  if (!trimmed) {
    NORMALIZED_KERNEL_FILE_CACHE.set(kernel, trimmed);
    return trimmed;
  }
  const parts = trimmed.split('/');
  const normalized = parts[parts.length - 1] ?? trimmed;
  NORMALIZED_KERNEL_FILE_CACHE.set(kernel, normalized);
  return normalized;
}

function getKernelPathStepsForSection(
  path,
  section,
  phase,
  layerIndex
) {
  switch (section) {
    case 'preLayer':
      return path.preLayer ?? [];
    case 'postLayer':
      return path.postLayer ?? [];
    case 'sampling':
      return path.sampling ?? [];
    case 'layer':
    default:
      return getLayerSteps(path, layerIndex, phase);
  }
}

function findStepByOp(steps, op) {
  let cache = STEP_BY_OP_CACHE.get(steps);
  if (!cache) {
    cache = new Map();
    STEP_BY_OP_CACHE.set(steps, cache);
  }
  if (cache.has(op)) {
    return cache.get(op);
  }
  const step = steps.find((entry) => entry.op === op) ?? null;
  cache.set(op, step);
  return step;
}

function pickOverrideConstants(constants, overrideKeys) {
  if (!constants || overrideKeys.size === 0) return {};
  const selected = {};
  for (const key of overrideKeys) {
    if (constants[key] !== undefined) {
      selected[key] = constants[key];
    }
  }
  return selected;
}

function overridesEqual(a, b) {
  const aKeys = Object.keys(a);
  const bKeys = Object.keys(b);
  if (aKeys.length !== bKeys.length) return false;
  for (const key of aKeys) {
    if (a[key] !== b[key]) return false;
  }
  return true;
}

function getConstantsCacheKey(constants) {
  if (!constants || typeof constants !== 'object') return '';
  const cached = CONSTANTS_CACHE_KEYS.get(constants);
  if (cached !== undefined) return cached;
  const keys = Object.keys(constants).sort();
  const key = keys.map((name) => {
    const value = constants[name];
    return `${name}:${typeof value}:${String(value)}`;
  }).join(',');
  CONSTANTS_CACHE_KEYS.set(constants, key);
  return key;
}

function resolveKernelVariant(
  operation,
  normalizedKernel,
  normalizedEntry,
  phase,
  constants
) {
  const variants = getKernelConfigs()[operation];
  if (!variants) return null;

  const entryMatches = [];
  let fallbackVariant = null;
  let fallbackCount = 0;

  for (const [variant, config] of Object.entries(variants)) {
    if (config.shaderFile !== normalizedKernel) continue;
    fallbackVariant = variant;
    fallbackCount += 1;
    if (config.entryPoint === normalizedEntry) {
      entryMatches.push({ variant, config });
    }
  }

  if (entryMatches.length === 1) {
    return entryMatches[0].variant;
  }
  if (entryMatches.length > 1) {
    const overrideKeys = new Set();
    for (const { config } of entryMatches) {
      const keys = Object.keys(config.wgslOverrides ?? {});
      for (const key of keys) overrideKeys.add(key);
    }
    if (overrideKeys.size > 0) {
      const requestedOverrides = pickOverrideConstants(constants, overrideKeys);
      const overrideMatches = entryMatches.filter(({ config }) =>
        overridesEqual(config.wgslOverrides ?? {}, requestedOverrides)
      );
      if (overrideMatches.length === 1) {
        return overrideMatches[0].variant;
      }
    }
  }
  if (entryMatches.length > 1 && phase) {
    const phasePrefix = `${phase}_`;
    const phaseMatch = entryMatches.find(({ variant }) => variant.startsWith(phasePrefix));
    if (phaseMatch) {
      return phaseMatch.variant;
    }
  }

  if (fallbackCount === 1) {
    return fallbackVariant;
  }
  return null;
}

function findKernelVariant(
  operation,
  kernel,
  entry,
  phase,
  constants
) {
  const normalizedKernel = normalizeKernelFile(kernel);
  const normalizedEntry = entry ?? DEFAULT_ENTRY;
  const cacheKey = [
    getKernelRegistryIdentity(),
    operation,
    normalizedKernel,
    normalizedEntry,
    phase ?? '',
    getConstantsCacheKey(constants),
  ].join('|');

  if (KERNEL_VARIANT_CACHE.has(cacheKey)) {
    return KERNEL_VARIANT_CACHE.get(cacheKey);
  }

  const variant = resolveKernelVariant(
    operation,
    normalizedKernel,
    normalizedEntry,
    phase,
    constants
  );
  if (KERNEL_VARIANT_CACHE.size >= MAX_KERNEL_VARIANT_CACHE_ENTRIES) {
    KERNEL_VARIANT_CACHE.clear();
  }
  KERNEL_VARIANT_CACHE.set(cacheKey, variant);
  return variant;
}

// Resolve exact declared shader, entry and overrides through the active registry.
export function getKernelPathStepConfig(operation, step, phase = null) {
  if (!step || typeof step.kernel !== 'string') return null;
  const variant = findKernelVariant(operation, step.kernel, step.entry, phase, step.constants);
  const config = variant == null ? null : getKernelConfigs()[operation]?.[variant];
  return config?.entryPoint === (step.entry ?? DEFAULT_ENTRY) ? config : null;
}

export function getKernelPathMatmulVariant(role, phase, layerIndex, path = undefined) {
  const lookupPath = path === undefined ? activeKernelPath : path;
  if (!lookupPath || !role) return null;
  const idx = layerIndex ?? 0;
  const cache = getPathLookupCache(lookupPath);
  const useFast = cache != null && isFastPhase(phase) && isNonNegInt(idx);
  const ov = useFast && hasLayerOverrides(lookupPath);
  if (useFast) {
    const cached = readRole(cache.matmulVariantFast[phase], role, idx, ov);
    if (cached !== undefined) return cached;
  }
  const step = getKernelPathMatmulStep(role, phase, layerIndex, lookupPath, MATMUL_STEP_ROLE_ALIASES);
  const variant = step ? findKernelVariant('matmul', step.kernel, step.entry, phase, step.constants) : null;
  return useFast ? writeRole(cache.matmulVariantFast[phase], role, idx, ov, variant) : variant;
}

export function getKernelPathMatmulConstants(role, phase, layerIndex, path = undefined) {
  const step = getKernelPathMatmulStep(role, phase, layerIndex, path, MATMUL_STEP_ROLE_ALIASES);
  return step?.constants ?? null;
}

export function getKernelPathMatmulPrecision(role, phase, layerIndex, path = undefined) {
  const lookupPath = path === undefined ? activeKernelPath : path;
  if (!lookupPath || !role) return null;
  const idx = layerIndex ?? 0;
  const cache = getPathLookupCache(lookupPath);
  const useFast = cache != null && isFastPhase(phase) && isNonNegInt(idx);
  const ov = useFast && hasLayerOverrides(lookupPath);
  if (useFast) {
    const cached = readRole(cache.matmulPrecisionFast[phase], role, idx, ov);
    if (cached !== undefined) return cached;
  }
  const step = getKernelPathMatmulStep(role, phase, layerIndex, lookupPath, MATMUL_PRECISION_ROLE_ALIASES);
  let precision = step?.precision ?? null;
  if (!precision && FUSED_FFN_PRECISION_FALLBACK_ROLES.has(role)) {
    precision = getKernelPathMatmulStep('ffn', phase, layerIndex, lookupPath)?.precision ?? null;
  }
  return useFast ? writeRole(cache.matmulPrecisionFast[phase], role, idx, ov, precision) : precision;
}

export function getKernelPathActivationSpec(op, phase, layerIndex, path) {
  if (path == null) return null;
  if (!['prefill', 'decode'].includes(phase) || !Number.isInteger(layerIndex) || layerIndex < 0) {
    throw new Error('Activation kernel lookup requires an explicit phase and layer index.');
  }
  const steps = getLayerSteps(path, layerIndex, phase).filter(
    step => step.op === 'activation' || (step.op === 'ffn' && step.kernel?.includes(op))
  );
  if (steps.length !== 1) {
    throw new Error(`Activation ${op} requires exactly one declared step at ${phase}/${layerIndex}; found ${steps.length}.`);
  }
  const step = steps[0];
  const variant = findKernelVariant(op, step.kernel, step.entry, phase, step.constants);
  if (!variant || getKernelConfigs()[op][variant].entryPoint !== step.entry) {
    throw new Error(`Activation ${op} has no exact registered kernel for ${step.kernel}#${step.entry}.`);
  }
  return { variant, constants: step.constants ?? null };
}

export function getKernelPathRMSNormSpec(op, section, phase, layerIndex, path) {
  if (path == null) return null;
  if (!op || !['layer', 'preLayer', 'postLayer'].includes(section)
    || !['prefill', 'decode'].includes(phase)
    || !Number.isInteger(layerIndex) || layerIndex < 0) {
    throw new Error('RMSNorm kernel lookup requires an explicit role, section, phase and layer index.');
  }
  const cache = getPathLookupCache(path);
  const ov = section === 'layer' && hasLayerOverrides(path);
  const bucket = cache ? cache.rmsnormSpecFast[section][phase] : null;
  if (bucket) {
    const cached = readRole(bucket, op, layerIndex, ov);
    if (cached !== undefined) return cached;
  }
  const steps = getKernelPathStepsForSection(path, section, phase, layerIndex).filter(step => step.op === op);
  if (steps.length !== 1) {
    throw new Error(`RMSNorm ${op} requires exactly one declared step at ${phase}/${layerIndex}; found ${steps.length}.`);
  }
  const step = steps[0];
  const variant = findKernelVariant('rmsnorm', step.kernel, step.entry, phase, step.constants);
  const config = getKernelConfigs().rmsnorm?.[variant];
  if (!config || config.entryPoint !== step.entry) {
    throw new Error(`RMSNorm ${op} has no exact registered kernel for ${step.kernel}#${step.entry}.`);
  }
  const inputDtype = step.precision?.inputDtype ?? step.precision?.activationDtype ?? path.activationDtype;
  if (!['f16', 'f32'].includes(inputDtype)) {
    throw new Error(`RMSNorm ${op} requires an explicit activation dtype.`);
  }
  const spec = Object.freeze({ variant, inputDtype, constants: step.constants ?? null });
  if (bucket && (!step.constants || Object.isFrozen(step.constants))) {
    writeRole(bucket, op, layerIndex, ov, spec);
  }
  return spec;
}

const QK_NORM_OPS = Object.freeze(['q_norm', 'k_norm']);

// Whether any step of the path declares Q/K head normalization (q_norm or k_norm).
export function kernelPathDeclaresQKNorm(path) {
  if (path == null) return false;
  return getKernelPathKernelSteps(path).some(step => QK_NORM_OPS.includes(step.op));
}

// The program a layer's q_norm or k_norm step declares, resolved exactly like the other norm
// roles. Null only when the path declares neither op anywhere (graphs signed before the steps
// existed; see resolvePairedQKNormVariant). Once declared, every role, layer and phase that
// normalizes needs exactly one step.
export function getKernelPathQKNormSpec(op, phase, layerIndex, path) {
  if (!QK_NORM_OPS.includes(op) || !['prefill', 'decode'].includes(phase) || !Number.isInteger(layerIndex) || layerIndex < 0) {
    throw new Error('Q/K head normalization lookup requires q_norm or k_norm, an explicit phase and a layer index.');
  }
  if (!kernelPathDeclaresQKNorm(path)) return null;
  return getKernelPathRMSNormSpec(op, 'layer', phase, layerIndex, path);
}

export function getKernelPathStepPrecision(
  op,
  section,
  phase,
  layerIndex,
  path = undefined
) {
  const lookupPath = path === undefined ? activeKernelPath : path;
  if (!lookupPath || !op || !section) return null;
  const cache = getPathLookupCache(lookupPath);
  const cacheKey = `${section}:${op}:${phase}:${layerIndex ?? 0}`;
  if (cache?.stepPrecision.has(cacheKey)) {
    return cache.stepPrecision.get(cacheKey);
  }
  const steps = getKernelPathStepsForSection(lookupPath, section, phase, layerIndex ?? 0);
  const step = findStepByOp(steps, op);
  const precision = step?.precision ?? null;
  cache?.stepPrecision.set(cacheKey, precision);
  return precision;
}

function getKernelPathMatmulStep(role, phase, layerIndex, path = undefined, aliasMap = MATMUL_STEP_ROLE_ALIASES) {
  const lookupPath = path === undefined ? activeKernelPath : path;
  if (!lookupPath || !role) return null;
  const aliasMapId = aliasMap === MATMUL_STEP_ROLE_ALIASES
    ? 'step'
    : (aliasMap === MATMUL_PRECISION_ROLE_ALIASES ? 'precision' : null);
  const cache = aliasMapId ? getPathLookupCache(lookupPath) : null;
  const idx = layerIndex ?? 0;
  const useFast = cache != null && isFastPhase(phase) && isNonNegInt(idx);
  const ov = useFast && hasLayerOverrides(lookupPath);
  if (useFast) {
    const cached = readRole(cache.matmulStepFast[aliasMapId][phase], role, idx, ov);
    if (cached !== undefined) return cached;
  } else if (cache) {
    const cacheKey = `${aliasMapId}:${role}:${phase}:${idx}`;
    if (cache.matmulSteps.has(cacheKey)) return cache.matmulSteps.get(cacheKey);
  }
  const alias = aliasMap[role] ?? { section: 'layer', ops: [role] };
  const steps = getKernelPathStepsForSection(lookupPath, alias.section, phase, idx);
  let resolved = (role === 'lm_head' && phase === 'prefill') ? findStepByOp(steps, 'lm_head_prefill') : null;
  if (!resolved) {
    for (const op of alias.ops) {
      const step = findStepByOp(steps, op);
      if (step) { resolved = step; break; }
    }
  }
  if (useFast) return writeRole(cache.matmulStepFast[aliasMapId][phase], role, idx, ov, resolved);
  cache?.matmulSteps.set(`${aliasMapId}:${role}:${phase}:${idx}`, resolved);
  return resolved;
}

export function getKernelPathAttentionVariant(
  phase,
  layerIndex,
  path = undefined
) {
  const lookupPath = path === undefined ? activeKernelPath : path;
  if (!lookupPath) return null;
  const cache = getPathLookupCache(lookupPath);
  const cacheKey = `${phase}:${layerIndex ?? 0}`;
  if (cache?.attentionVariant.has(cacheKey)) {
    return cache.attentionVariant.get(cacheKey);
  }
  const steps = getKernelPathStepsForSection(lookupPath, 'layer', phase, layerIndex ?? 0);
  const step = findStepByOp(steps, 'attention');
  if (!step) {
    cache?.attentionVariant.set(cacheKey, null);
    return null;
  }
  const variant = findKernelVariant('attention', step.kernel, step.entry, phase, step.constants);
  cache?.attentionVariant.set(cacheKey, variant);
  return variant;
}

export function getKernelPathAttentionPrecision(
  phase,
  layerIndex,
  path = undefined
) {
  const lookupPath = path === undefined ? activeKernelPath : path;
  if (!lookupPath) return null;
  const cache = getPathLookupCache(lookupPath);
  const cacheKey = `${phase}:${layerIndex ?? 0}`;
  if (cache?.attentionPrecision.has(cacheKey)) {
    return cache.attentionPrecision.get(cacheKey);
  }
  const steps = getKernelPathStepsForSection(lookupPath, 'layer', phase, layerIndex ?? 0);
  const step = findStepByOp(steps, 'attention');
  const precision = step?.precision ?? null;
  cache?.attentionPrecision.set(cacheKey, precision);
  return precision;
}

// =============================================================================
// Active Kernel Path Registry
// =============================================================================

let activeKernelPath = null;
let activeKernelPathSource = 'none';
let activeKernelPathPolicy = DEFAULT_KERNEL_PATH_POLICY;

export function setActiveKernelPath(path, source = 'none', policy = undefined) {
  invalidateKernelPathCache(activeKernelPath);
  invalidateKernelPathCache(path);
  activeKernelPath = path;
  activeKernelPathSource = path ? source : 'none';
  activeKernelPathPolicy = mergeKernelPathPolicy(DEFAULT_KERNEL_PATH_POLICY, policy);
}

export function resolveUniqueLayerStep(kernelPath, layerIdx, phase, stepOp, kernelOp = stepOp) {
  const steps = getLayerSteps(kernelPath, layerIdx, phase).filter((step) => step.op === stepOp);
  if (steps.length === 0) {
    return { present: false, step: null, config: null };
  }
  const step = steps.length === 1 ? steps[0] : null;
  const config = step ? getKernelPathStepConfig(kernelOp, step, phase) : null;
  return { present: true, step, config };
}

export function getActiveKernelPath() {
  return activeKernelPath;
}

export function getActiveKernelPathSource() {
  return activeKernelPathSource;
}

export function getActiveKernelPathPolicy() {
  return {
    mode: activeKernelPathPolicy.mode,
    sourceScope: [...activeKernelPathPolicy.sourceScope],
    allowSources: [...activeKernelPathPolicy.sourceScope],
    onIncompatible: activeKernelPathPolicy.onIncompatible,
  };
}

export function getKernelPathStrict() {
  // Kernel-path overrides stay strict; capability-aware policy is handled at path-selection time.
  return true;
}

function getKernelPathKernelSteps(lookupPath) {
  const cache = getPathLookupCache(lookupPath);
  if (cache?.kernelSteps) return cache.kernelSteps;
  const kernelSteps = [
    ...(lookupPath.decode?.steps ?? []),
    ...(lookupPath.prefill?.steps ?? []),
    ...(lookupPath.preLayer ?? []),
    ...(lookupPath.postLayer ?? []),
    ...(lookupPath.layerOverrides?.flatMap((override) => [
      ...(override?.steps ?? []),
      ...(override?.decode?.steps ?? []),
      ...(override?.prefill?.steps ?? []),
    ]) ?? []),
  ];
  if (cache) {
    cache.kernelSteps = kernelSteps;
  }
  return kernelSteps;
}

export function isKernelPathFusedQ4K(path = undefined) {
  const lookupPath = path === undefined ? activeKernelPath : path;
  if (!lookupPath) return false;
  const kernelSteps = getKernelPathKernelSteps(lookupPath);
  return kernelSteps.some((step) => step.kernel.includes('fused_matmul_q4'));
}

export function kernelPathRequiresF32MatmulWeights(path = undefined) {
  return kernelPathRequiresWeightDtype(path, 'f32', 'matmul');
}

export function kernelPathRequiresWeightDtype(path = undefined, weightDtype, operation = undefined) {
  const lookupPath = path === undefined ? activeKernelPath : path;
  if (!lookupPath) return false;
  const kernelSteps = getKernelPathKernelSteps(lookupPath);
  return kernelSteps.some((step) => {
    const normalizedKernel = normalizeKernelFile(step.kernel);
    const normalizedEntry = step.entry ?? DEFAULT_ENTRY;
    const operations = operation ? [operation] : Object.keys(getKernelConfigs());
    return operations.some((name) => {
      const variant = findKernelVariant(name, normalizedKernel, normalizedEntry, null, step.constants);
      return variant != null && getKernelConfigs()[name]?.[variant]?.weightDtype === weightDtype;
    });
  });
}

export function kernelPathRequiresBF16Weights(path = undefined) {
  return kernelPathRequiresWeightDtype(path, 'bf16');
}

export function isKernelPathDequant(path = undefined) {
  const lookupPath = path === undefined ? activeKernelPath : path;
  if (!lookupPath) return false;
  const kernelSteps = getKernelPathKernelSteps(lookupPath);
  return kernelSteps.some((step) => step.kernel.startsWith('matmul_'));
}

// =============================================================================
// Debug/Logging
// =============================================================================

export function getKernelPathStats(path) {
  const allKernels = new Set();

  const collectKernels = (steps) => {
    for (const step of steps) {
      allKernels.add(step.kernel);
    }
  };

  collectKernels(path.decode.steps);
  if (path.prefill) collectKernels(path.prefill.steps);
  if (path.preLayer) collectKernels(path.preLayer);
  if (path.postLayer) collectKernels(path.postLayer);
  if (path.sampling) collectKernels(path.sampling);

  return {
    decodeSteps: path.decode.steps.length,
    prefillSteps: path.prefill?.steps.length ?? path.decode.steps.length,
    uniqueKernels: allKernels.size,
    hasLayerOverrides: !!path.layerOverrides?.length,
  };
}
