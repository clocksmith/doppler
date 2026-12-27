import { GB, KB } from './units.schema.js';

// =============================================================================
// Buffer Pool Config
// =============================================================================

export const DEFAULT_BUFFER_POOL_BUCKET_CONFIG = {
  minBucketSizeBytes: 256, // 256 bytes (WebGPU alignment)
  largeBufferThresholdBytes: 64 * KB,
  largeBufferStepBytes: 64 * KB,
};

// =============================================================================
// Buffer Pool Limits Config
// =============================================================================

// Half the device's maxBufferSize, but 1 to 2 GiB. A much smaller limit held more memory than
// no limit: buffers wait for the GPU queue before they are destroyed, and are created again.
export function resolveAutomaticIdleBytes(maxBufferSize = Infinity) {
  return Math.min(2 * GB, Math.max(GB, Math.floor(maxBufferSize / 2)));
}

export const DEFAULT_BUFFER_POOL_LIMITS_CONFIG = {
  maxBuffersPerBucket: 1024,
  maxTotalPooledBuffers: 4096,
  maxIdleBytes: null, // Automatic: resolveAutomaticIdleBytes.
};

// =============================================================================
// Buffer Pool Alignment Config
// =============================================================================

export const DEFAULT_BUFFER_POOL_ALIGNMENT_CONFIG = {
  alignmentBytes: 256, // WebGPU buffer alignment
};

// =============================================================================
// Buffer Pool Budget Config
// =============================================================================

export const DEFAULT_BUFFER_POOL_BUDGET_CONFIG = {
  maxTotalBytes: 0, // 0 disables hard budget
  highWatermarkRatio: 0.9,
  emergencyTrimTargetRatio: 0.75,
  hardFailOnBudgetExceeded: true,
};

// =============================================================================
// Complete Buffer Pool Config
// =============================================================================

export const DEFAULT_BUFFER_POOL_CONFIG = {
  bucket: DEFAULT_BUFFER_POOL_BUCKET_CONFIG,
  limits: DEFAULT_BUFFER_POOL_LIMITS_CONFIG,
  alignment: DEFAULT_BUFFER_POOL_ALIGNMENT_CONFIG,
  budget: DEFAULT_BUFFER_POOL_BUDGET_CONFIG,
};
