/** Shared local error identity; domain subclasses retain their names, codes and details. */
export class DopplerErrorBase extends Error {
  /** @param {string} message @param {ErrorOptions & { code?: string }} [options] */
  constructor(message, options) {
    super(message, options);
    if (options?.code !== undefined) this.code = options.code;
  }
}

/** @type {typeof import('./doppler-error.js').createAbortError} */
export function createAbortError(message = 'operation aborted') {
  const error = new Error(message);
  error.name = 'AbortError';
  return error;
}

/** @type {typeof import('./doppler-error.js').isAbortError} */
export function isAbortError(error) {
  if (!error || typeof error !== 'object') return false;
  const { name, code } = /** @type {{ name?: unknown, code?: unknown }} */ (error);
  return name === 'AbortError' || code === 'ABORT_ERR' || code === 20;
}

// The one test for "the caller stopped this". Callers that see it must not fall back, retry,
// or record a failure. A caller's deadline or custom reason is recognized through its signal;
// a timeout raised by a deeper owner is an ordinary failure that may be retried.
/** @type {typeof import('./doppler-error.js').isCancellation} */
export function isCancellation(error, signal) {
  return signal?.aborted === true || isAbortError(error);
}

// Retry backoff that ends when the caller cancels, instead of sleeping through it.
/** @type {typeof import('./doppler-error.js').waitUnlessAborted} */
export function waitUnlessAborted(delayMs, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason);
      return;
    }
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason);
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, delayMs);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

export const ERROR_CODES = Object.freeze({
  CONFIG_INVALID: 'DOPPLER_CONFIG_INVALID',
  GPU_UNAVAILABLE: 'DOPPLER_GPU_UNAVAILABLE',
  GPU_DEVICE_FAILED: 'DOPPLER_GPU_DEVICE_FAILED',
  GPU_OOM: 'DOPPLER_GPU_OOM',
  RESIDENT_OUTPUT_LIMIT: 'DOPPLER_RESIDENT_OUTPUT_LIMIT',
  RESIDENT_PREPARATION_TIMEOUT: 'DOPPLER_RESIDENT_PREPARATION_TIMEOUT',
  GENERATION_OUTPUT_INVALID: 'DOPPLER_GENERATION_OUTPUT_INVALID',
  PROMPT_TOO_LONG: 'DOPPLER_PROMPT_TOO_LONG',
  GPU_DEVICE_LOST: 'DOPPLER_GPU_DEVICE_LOST',
  GPU_TIMEOUT: 'DOPPLER_GPU_TIMEOUT',
  GPU_UNSUPPORTED_ADAPTER: 'DOPPLER_GPU_UNSUPPORTED_ADAPTER',
  PROVIDER_LOCAL_FAILED: 'DOPPLER_PROVIDER_LOCAL_FAILED',
  PROVIDER_FALLBACK_FAILED: 'DOPPLER_PROVIDER_FALLBACK_FAILED',
  PROVIDER_FALLBACK_NOT_CONFIGURED: 'DOPPLER_PROVIDER_FALLBACK_NOT_CONFIGURED',
  PROVIDER_POLICY_DENIED: 'DOPPLER_PROVIDER_POLICY_DENIED',
  PROVIDER_NETWORK_FAILED: 'DOPPLER_PROVIDER_NETWORK_FAILED',
  LOADER_MANIFEST_INVALID: 'DOPPLER_LOADER_MANIFEST_INVALID',
  LOADER_SHARD_INDEX_INVALID: 'DOPPLER_LOADER_SHARD_INDEX_INVALID',
  DISTRIBUTION_P2P_CONTRACT_UNSUPPORTED: 'DOPPLER_DISTRIBUTION_P2P_CONTRACT_UNSUPPORTED',
  DISTRIBUTION_P2P_TRANSPORT_UNCONFIGURED: 'DOPPLER_DISTRIBUTION_P2P_TRANSPORT_UNCONFIGURED',
  DISTRIBUTION_P2P_TRANSPORT_UNAVAILABLE: 'DOPPLER_DISTRIBUTION_P2P_TRANSPORT_UNAVAILABLE',
  DISTRIBUTION_P2P_TRANSPORT_TIMEOUT: 'DOPPLER_DISTRIBUTION_P2P_TRANSPORT_TIMEOUT',
  DISTRIBUTION_P2P_TRANSPORT_ABORTED: 'DOPPLER_DISTRIBUTION_P2P_TRANSPORT_ABORTED',
  DISTRIBUTION_P2P_TRANSPORT_INTEGRITY_MISMATCH: 'DOPPLER_DISTRIBUTION_P2P_TRANSPORT_INTEGRITY_MISMATCH',
  DISTRIBUTION_P2P_TRANSPORT_POLICY_DENIED: 'DOPPLER_DISTRIBUTION_P2P_TRANSPORT_POLICY_DENIED',
  DISTRIBUTION_P2P_TRANSPORT_INTERNAL: 'DOPPLER_DISTRIBUTION_P2P_TRANSPORT_INTERNAL',
  DISTRIBUTION_P2P_TRANSPORT_PAYLOAD_INVALID: 'DOPPLER_DISTRIBUTION_P2P_TRANSPORT_PAYLOAD_INVALID',
  DISTRIBUTION_SHARD_HASH_MISMATCH: 'DOPPLER_DISTRIBUTION_SHARD_HASH_MISMATCH',
  DISTRIBUTION_SHARD_SIZE_MISMATCH: 'DOPPLER_DISTRIBUTION_SHARD_SIZE_MISMATCH',
  DISTRIBUTION_SHARD_MANIFEST_VERSION_SET_MISMATCH: 'DOPPLER_DISTRIBUTION_SHARD_MANIFEST_VERSION_SET_MISMATCH',
  DISTRIBUTED_PLAN_STALE: 'DOPPLER_DISTRIBUTED_PLAN_STALE',
  DISTRIBUTED_PLAN_INVALID: 'DOPPLER_DISTRIBUTED_PLAN_INVALID',
  DISTRIBUTED_PLAN_ARTIFACT_MISMATCH: 'DOPPLER_DISTRIBUTED_PLAN_ARTIFACT_MISMATCH',
  DISTRIBUTED_PLAN_TOPOLOGY_UNFIT: 'DOPPLER_DISTRIBUTED_PLAN_TOPOLOGY_UNFIT',
  DISTRIBUTED_PLAN_UNSUPPORTED: 'DOPPLER_DISTRIBUTED_PLAN_UNSUPPORTED',
  COLLECTIVE_BUFFER_EXHAUSTED: 'DOPPLER_COLLECTIVE_BUFFER_EXHAUSTED',
  COLLECTIVE_TIMEOUT: 'DOPPLER_COLLECTIVE_TIMEOUT',
  COLLECTIVE_ABORTED: 'DOPPLER_COLLECTIVE_ABORTED',
  COLLECTIVE_PAYLOAD_INVALID: 'DOPPLER_COLLECTIVE_PAYLOAD_INVALID',
  COLLECTIVE_INTEGRITY_MISMATCH: 'DOPPLER_COLLECTIVE_INTEGRITY_MISMATCH',
  DISTRIBUTED_STAGE_UNRECOVERABLE: 'DOPPLER_DISTRIBUTED_STAGE_UNRECOVERABLE',
});

// Validate that all error code values are unique at module init time.
// Duplicate values would cause ambiguous error identification.
const seenCodeValues = new Set();
for (const [key, value] of Object.entries(ERROR_CODES)) {
  if (seenCodeValues.has(value)) {
    throw new Error(`DopplerError: duplicate error code value "${value}" for key "${key}".`);
  }
  seenCodeValues.add(value);
}

/** @type {typeof import('./doppler-error.js').createDopplerError} */
export function createDopplerError(code, message, options) {
  if (!seenCodeValues.has(code)) {
    throw new Error(`DopplerError: unknown error code "${code}". Register it in ERROR_CODES first.`);
  }
  return Object.assign(new DopplerErrorBase(`[${code}] ${message}`, options), { code });
}
