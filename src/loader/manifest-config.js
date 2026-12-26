
import { getDevice, getKernelCapabilities } from '../gpu/device.js';
import { getRuntimeConfig } from '../config/runtime.js';
import { DTYPE_SIZES } from '../config/schema/index.js';
import { shouldDequantizeToF16 } from './dtype-utils.js';
import { formatBytes } from '../storage/quota.js';
import { log, trace as debugTrace } from '../debug/index.js';
import { selectRuleValue } from '../rules/rule-registry.js';
import { ggufBlockBytes, isGgufBlockDtype } from '../formats/gguf/block-storage.js';

const STREAMABLE_DTYPES = new Set(['F16', 'F32', 'BF16']);

// ============================================================================
// Norm Weight Offset Detection
// ============================================================================

/** @type {typeof import('./manifest-config.js').needsNormWeightOffset} */
export function needsNormWeightOffset(manifest) {
  if (!manifest) {
    debugTrace.loader('_needsNormWeightOffset: no manifest');
    return false;
  }

  const inferenceFlag = manifest.inference?.normalization?.rmsNormWeightOffset;
  if (inferenceFlag == null) {
    const modelId = manifest.modelId ?? 'unknown';
    throw new Error(
      `Manifest "${modelId}" is missing inference.normalization.rmsNormWeightOffset. ` +
      'Re-convert the model with a complete manifest.inference config.'
    );
  }

  if (inferenceFlag) {
    debugTrace.loader('RMSNorm weight offset enabled (manifest.inference.normalization.rmsNormWeightOffset=true)');
  }
  return inferenceFlag;
}

// ============================================================================
// Large Weight Handling
// ============================================================================

export function getLargeWeightConfig() {
  const config = getRuntimeConfig().inference.largeWeights;
  if (!config) {
    throw new Error('runtime.inference.largeWeights is required');
  }
  return config;
}

export function getLargeWeightMaxBytes() {
  const config = getLargeWeightConfig();
  if (!config.enabled) return null;

  const device = getDevice();
  if (!device) return null;

  const safety = Math.min(Math.max(config.safetyRatio, 0.1), 1);
  const maxBinding = Math.min(
    device.limits.maxStorageBufferBindingSize,
    device.limits.maxBufferSize
  );
  return Math.floor(maxBinding * safety);
}

/** @type {typeof import('./manifest-config.js').estimateMatmulWeightBytes} */
export function estimateMatmulWeightBytes(location, gpuCapabilities, keepF32Weights) {
  if (!location.shape || location.shape.length === 0) return null;

  const numElements = location.shape.reduce((a, b) => a * b, 1);
  if (!Number.isFinite(numElements) || numElements <= 0) return null;

  const dtype = resolveMatmulWeightDtype(location, gpuCapabilities, keepF32Weights);
  if (isGgufBlockDtype(dtype)) {
    return { bytes: ggufBlockBytes(location.shape, dtype), dtype };
  }
  const bytesPerElement = DTYPE_SIZES[selectRuleValue('shared', 'dtype', 'f16OrF32FromDtype', { dtype })];
  return { bytes: numElements * bytesPerElement, dtype };
}

/** @type {typeof import('./manifest-config.js').resolveMatmulWeightDtype} */
export function resolveMatmulWeightDtype(location, gpuCapabilities, keepF32Weights) {
  const caps = gpuCapabilities || getKernelCapabilities();
  const hasF16 = caps?.hasF16 ?? false;
  const isMatmulWeight = shouldDequantizeToF16(location);

  return selectRuleValue('loader', 'weights', 'matmulWeightDtype', {
    locationDtype: location.dtype,
    hasF16,
    isMatmulWeight,
    keepF32Weights: Boolean(keepF32Weights),
  });
}

/** @type {typeof import('./manifest-config.js').requiresCpuF16ToF32MatmulMaterialization} */
export function requiresCpuF16ToF32MatmulMaterialization(location, gpuCapabilities, keepF32Weights) {
  if (location?.dtype !== 'F16' || !location?.role) return false;
  return resolveMatmulWeightDtype(location, gpuCapabilities, keepF32Weights) === 'f32';
}

/** @type {typeof import('./manifest-config.js').resolveWeightLayout} */
export function resolveWeightLayout(location) {
  const isEmbedding = location.role === 'embedding' || location.role === 'lm_head';
  const useColumnWise = isEmbedding && location.shape?.length === 2
    ? location.shape[0] < location.shape[1]
    : false;

  return selectRuleValue('loader', 'weights', 'weightLayout', {
    layout: location.layout ?? null,
    useColumnWise,
  });
}

/** @type {typeof import('./manifest-config.js').resolveLargeWeightOverrides} */
export function resolveLargeWeightOverrides(manifestOverrides, runtimeOverrides) {
  if (Array.isArray(runtimeOverrides)) {
    return runtimeOverrides;
  }
  if (Array.isArray(manifestOverrides)) {
    return manifestOverrides;
  }
  return runtimeOverrides ?? null;
}

/** @type {typeof import('./manifest-config.js').shouldStreamLargeWeight} */
export function shouldStreamLargeWeight(name, location, label, gpuCapabilities, keepF32Weights, manifestOverrides = null) {
  // Runtime profiles may explicitly replace manifest residency overrides with
  // an array, including [] to request ordinary large-weight streaming policy.
  const overrides = resolveLargeWeightOverrides(
    manifestOverrides,
    getLargeWeightConfig().gpuResidentOverrides
  );
  if (Array.isArray(overrides) && overrides.includes(name)) {
    log.info(
      'Loader',
      `${label} weight "${name}" forced GPU-resident via inference.largeWeights.gpuResidentOverrides.`
    );
    return false;
  }

  const maxBytes = getLargeWeightMaxBytes();
  if (!maxBytes) return false;

  const estimate = estimateMatmulWeightBytes(location, gpuCapabilities, keepF32Weights);
  if (!estimate) return false;

  if (estimate.bytes <= maxBytes) return false;

  // Check if dtype can be streamed (only float types)
  const canStream = STREAMABLE_DTYPES.has(location.dtype);
  if (!canStream) {
    log.warn(
      'Loader',
      `${label} weight "${name}" (${formatBytes(estimate.bytes)}) exceeds GPU binding limit (${formatBytes(maxBytes)}) ` +
      `but dtype ${location.dtype} cannot be streamed. Regenerate with F16/F32 weights.`
    );
    return false;
  }

  log.warn(
    'Loader',
    `${label} weight "${name}" (${formatBytes(estimate.bytes)}) exceeds GPU binding limit (${formatBytes(maxBytes)}). ` +
    'Using CPU-backed streaming.'
  );
  return true;
}

// ============================================================================
// MoE Detection
// ============================================================================

/** @type {typeof import('./manifest-config.js').isMoEModel} */
export function isMoEModel(manifest) {
  if (!manifest) return false;

  // Explicit MoE config
  return (manifest.moeConfig?.numExperts ?? 0) > 1;
}
