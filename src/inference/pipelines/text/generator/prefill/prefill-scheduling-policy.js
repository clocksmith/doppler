// Replaceable JavaScript prefill scheduling policy applied at completed chunk boundaries.

const VALID_POLICY_ID = /^[a-zA-Z][a-zA-Z0-9_-]*$/;
const VALID_SUBMIT_MODES = new Set(['sync', 'async']);
const VALID_YIELD_MODES = new Set(['none', 'macrotask', 'animation-frame']);
const ALLOWED_POLICY_KEYS = new Set([
  'id',
  'chunkLayers',
  'chunkSubmitMode',
  'maxInFlightChunks',
  'tokenChunkSize',
  'yieldBetweenChunks',
]);

/** @type {typeof import('./prefill-scheduling-policy.js').PREFILL_POLICY_THROUGHPUT} */
export const PREFILL_POLICY_THROUGHPUT = Object.freeze({
  id: 'throughput',
  chunkLayers: null,
  chunkSubmitMode: 'async',
  maxInFlightChunks: null,
  tokenChunkSize: null,
  yieldBetweenChunks: 'none',
});

/** @type {typeof import('./prefill-scheduling-policy.js').PREFILL_POLICY_INTERACTIVE} */
export const PREFILL_POLICY_INTERACTIVE = Object.freeze({
  id: 'interactive',
  chunkLayers: 1,
  chunkSubmitMode: 'sync',
  maxInFlightChunks: 1,
  tokenChunkSize: 64,
  yieldBetweenChunks: 'animation-frame',
});

/**
 * @param {unknown} value
 * @param {string} field
 * @returns {number | null}
 */
function validatePositiveIntOrNull(value, field) {
  if (value === undefined || value === null) return null;
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value <= 0) {
    throw new Error(`[PrefillPolicy] ${field} must be null or a positive safe integer; got ${JSON.stringify(value)}.`);
  }
  return value;
}

/** @type {typeof import('./prefill-scheduling-policy.js').normalizePrefillSchedulingPolicy} */
export function normalizePrefillSchedulingPolicy(policy) {
  if (policy === null || policy === undefined) return null;
  if (typeof policy !== 'object' || Array.isArray(policy)) {
    throw new Error('[PrefillPolicy] policy must be null or a plain object.');
  }
  for (const key of Object.keys(policy)) {
    if (!ALLOWED_POLICY_KEYS.has(key)) {
      throw new Error(`[PrefillPolicy] unknown policy field "${key}".`);
    }
  }
  const id = policy.id;
  if (typeof id !== 'string' || !VALID_POLICY_ID.test(id)) {
    throw new Error(`[PrefillPolicy] id must be a non-empty identifier matching ${VALID_POLICY_ID}; got ${JSON.stringify(id)}.`);
  }
  const chunkLayers = validatePositiveIntOrNull(policy.chunkLayers, 'chunkLayers');
  const maxInFlightChunks = validatePositiveIntOrNull(policy.maxInFlightChunks, 'maxInFlightChunks');
  const tokenChunkSize = validatePositiveIntOrNull(policy.tokenChunkSize, 'tokenChunkSize');

  const chunkSubmitMode = policy.chunkSubmitMode ?? null;
  if (chunkSubmitMode !== null && !VALID_SUBMIT_MODES.has(chunkSubmitMode)) {
    throw new Error(`[PrefillPolicy] chunkSubmitMode must be null, "sync", or "async"; got ${JSON.stringify(chunkSubmitMode)}.`);
  }

  const yieldBetweenChunks = policy.yieldBetweenChunks ?? 'none';
  if (!VALID_YIELD_MODES.has(yieldBetweenChunks)) {
    throw new Error(`[PrefillPolicy] yieldBetweenChunks must be "none", "macrotask", or "animation-frame"; got ${JSON.stringify(yieldBetweenChunks)}.`);
  }

  return Object.freeze({
    id,
    chunkLayers,
    chunkSubmitMode,
    maxInFlightChunks,
    tokenChunkSize,
    yieldBetweenChunks,
  });
}

/** @type {typeof import('./prefill-scheduling-policy.js').resolveLivePrefillPolicy} */
export function resolveLivePrefillPolicy(state, fallback) {
  const policy = state?.prefillSchedulingPolicy ?? null;
  return {
    policyId: policy?.id ?? 'default',
    chunkLayers: policy?.chunkLayers ?? fallback.chunkLayers,
    chunkSubmitMode: policy?.chunkSubmitMode ?? fallback.chunkSubmitMode,
    maxInFlightChunks: policy?.maxInFlightChunks ?? fallback.maxInFlightChunks,
    yieldBetweenChunks: policy?.yieldBetweenChunks ?? 'none',
  };
}

// What the layers of one prefill submission should take together. Windows resets a GPU that does not
// yield for 2 s. This shortens submissions and bounds none: one layer can take longer by itself.
const TARGET_SUBMISSION_MS = 500;
// A prompt up to this length is submitted as configured, without measuring.
const UNPACED_TOKENS = 64;

/** @type {typeof import('./prefill-scheduling-policy.js').createPrefillPace} */
export function createPrefillPace(numTokens, layerTypes) {
  // Full attention grows faster with the prompt than linear attention, so each kind of layer has
  // its own time: the latest one. A pause of the process in one wait is forgotten with the next.
  /** @type {Map<string, number>} */
  const layerMs = new Map();
  /** @type {(layer: number, layers: number) => string[]} */
  const kindsOf = (layer, layers) =>
    Array.from({ length: layers }, (_, i) => layerTypes?.[layer - layers + 1 + i] ?? 'layer');
  /** @type {(kinds: string[]) => number} */
  const expectedMs = (kinds) => kinds.reduce((sum, kind) => sum + (layerMs.get(kind) ?? Infinity), 0);
  return {
    isFull: (layer, layers) => numTokens > UNPACED_TOKENS
      && expectedMs(kindsOf(layer + 1, layers + 1)) > TARGET_SUBMISSION_MS,
    record(layer, layers, waitMs) {
      const kinds = kindsOf(layer, layers);
      const expected = expectedMs(kinds);
      for (const kind of new Set(kinds)) {
        // A clock that stands still, runs backwards or gives no number says nothing: time it again.
        if (!(waitMs > 0 && waitMs < Infinity)) layerMs.delete(kind);
        // Kinds share a group's time as before; with one that has no time yet, each counts it whole.
        else layerMs.set(kind, expected < Infinity ? (layerMs.get(kind) ?? 0) * (waitMs / expected) : waitMs);
      }
    },
  };
}

/** @type {typeof import('./prefill-scheduling-policy.js').yieldPrefillBoundary} */
export async function yieldPrefillBoundary(yieldMode, signal) {
  if (!yieldMode || yieldMode === 'none') return;
  if (yieldMode === 'animation-frame' && typeof globalThis.requestAnimationFrame === 'function') {
    await new Promise((resolve) => globalThis.requestAnimationFrame(() => resolve(undefined)));
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  if (signal?.aborted) {
    const reason = typeof signal.reason === 'string' ? signal.reason : 'Doppler: prefill aborted';
    const err = new Error(reason);
    err.name = 'AbortError';
    /** @type {Error & { code?: string }} */ (err).code = 'ABORT_ERR';
    throw err;
  }
}

/** @type {typeof import('./prefill-scheduling-policy.js').submitPrefillLayerChunk} */
export async function submitPrefillLayerChunk(args) {
  const {
    state,
    layer,
    layers,
    pace,
    numLayers,
    numTokens,
    startPos,
    baseChunkLayers,
    fallbackSubmitMode,
    resolveMaxInFlight,
    lastPolicyId,
    currentRecorder,
    submittedChunks,
    settleSubmittedChunks,
    recordRecorderStats,
    recordProfile,
    opts,
  } = args;
  const fallbackMaxInFlight = fallbackSubmitMode === 'async' || state?.prefillSchedulingPolicy?.chunkSubmitMode === 'async'
    ? resolveMaxInFlight()
    : 1;
  const livePolicy = resolveLivePrefillPolicy(state, {
    chunkLayers: baseChunkLayers,
    chunkSubmitMode: fallbackSubmitMode,
    maxInFlightChunks: fallbackMaxInFlight,
  });
  let nextPolicyId = lastPolicyId;
  if (livePolicy.policyId !== lastPolicyId) {
    state.stats.prefillPolicyTransitions.push({
      kind: 'layer-chunk',
      layer,
      fromPolicyId: lastPolicyId,
      toPolicyId: livePolicy.policyId,
    });
    nextPolicyId = livePolicy.policyId;
  }
  const chunkSubmitStart = performance.now();
  recordRecorderStats(state, currentRecorder);
  if (livePolicy.chunkSubmitMode === 'async' && !opts.profile) {
    currentRecorder.submit({ cleanup: 'queue' });
    submittedChunks.push(currentRecorder);
    while (submittedChunks.length >= livePolicy.maxInFlightChunks) {
      await submittedChunks[0].completeDeferredCleanup();
      submittedChunks.shift();
    }
  } else {
    if (submittedChunks.length > 0) {
      await settleSubmittedChunks();
    }
    const submitStart = performance.now();
    await currentRecorder.submitAndWait();
    pace.record(layer, layers, performance.now() - submitStart);
    await recordProfile(currentRecorder);
  }
  const chunkSubmitWaitMs = performance.now() - chunkSubmitStart;
  state.stats.prefillChunkCount = (state.stats.prefillChunkCount ?? 0) + 1;
  if (typeof opts?.onPrefillChunkBoundary === 'function') {
    await opts.onPrefillChunkBoundary({
      kind: 'layer-chunk',
      layer,
      layers,
      numLayers,
      numTokens,
      startPos,
      policyId: livePolicy.policyId,
      chunkLayers: livePolicy.chunkLayers,
      chunkSubmitMode: livePolicy.chunkSubmitMode,
      maxInFlightChunks: livePolicy.maxInFlightChunks,
      yieldBetweenChunks: livePolicy.yieldBetweenChunks,
      chunkSubmitWaitMs,
    });
  }
  const postBoundaryYield = state?.prefillSchedulingPolicy?.yieldBetweenChunks ?? livePolicy.yieldBetweenChunks;
  await yieldPrefillBoundary(postBoundaryYield, opts?.signal);
  return { policyId: nextPolicyId, chunkSubmitWaitMs };
}
