import { ERROR_CODES, createDopplerError } from '../../../../../errors/doppler-error.js';
import { getKernelThresholdSnapshot } from "../../../../../config/schema/index.js";

export { releasePerLayerInputBuffer } from "../../per-layer/per-layer-buffer.js";

/** @type {typeof import('./prefill-policy.js').resolvePrefillMaxInFlightChunks} */
export function resolvePrefillMaxInFlightChunks(state) {
  const override = state?.prefillSchedulingPolicy?.maxInFlightChunks;
  if (override !== undefined && override !== null) {
    return override;
  }
  const limit = state?.runtimeConfig?.inference?.session?.prefillMaxInFlightChunks;
  if (typeof limit !== 'number' || !Number.isSafeInteger(limit) || limit <= 0) {
    throw new Error('inference.session.prefillMaxInFlightChunks is required and must be a positive safe integer.');
  }
  return limit;
}

/** @type {typeof import('./prefill-policy.js').resolveContextLength} */
export function resolveContextLength(state) {
  return Math.min(...[
    state.modelConfig?.maxSeqLen,
    state.runtimeConfig?.inference?.session?.kvcache?.maxSeqLen,
    state.kvCache?.maxSeqLen,
  ].map((length) => (typeof length === 'number' && length > 0 ? length : Infinity)));
}

/** @type {typeof import('./prefill-policy.js').assertPromptFitsContext} */
export function assertPromptFitsContext(state, numTokens) {
  const length = resolveContextLength(state);
  const total = state.currentSeqLen + numTokens;
  if (total <= length) return;
  const allowed = state.modelConfig?.maxSeqLen;
  throw Object.assign(createDopplerError(
    ERROR_CODES.PROMPT_TOO_LONG,
    `The prompt has ${total} tokens and this session holds ${length}.` +
    (allowed != null && allowed > length
      ? ` The model allows ${allowed}: set runtimeConfig.inference.session.kvcache.maxSeqLen, which takes more memory.` : '')
  ), { promptTokens: total, contextTokens: length });
}

/** @type {typeof import('./prefill-policy.js').resolveEffectivePrefillTokenChunkSize} */
export function resolveEffectivePrefillTokenChunkSize(state) {
  const override = state?.prefillSchedulingPolicy?.tokenChunkSize;
  if (override !== undefined && override !== null) {
    return override;
  }
  const runtimeSession = state?.runtimeConfig?.inference?.session;
  const runtimeChunkSize = runtimeSession?.prefillTokenChunkSize;
  if (runtimeChunkSize !== undefined && runtimeChunkSize !== null) {
    return runtimeChunkSize;
  }
  const modelSession = state?.modelConfig?.sessionSettings;
  if (modelSession?.prefillTokenChunkSize !== undefined) {
    return modelSession.prefillTokenChunkSize;
  }
  return runtimeChunkSize;
}

/** @type {typeof import('./prefill-policy.js').resolvePrefillTokenChunkSize} */
export function resolvePrefillTokenChunkSize(state, numTokens) {
  const chunkSize = resolveEffectivePrefillTokenChunkSize(state);
  if (chunkSize === undefined) {
    throw new Error('inference.session.prefillTokenChunkSize is required; use null to disable token-chunked prefill.');
  }
  const schedule = state?.modelConfig?.executionSchedule ?? null;
  const slidingWindow = state?.modelConfig?.slidingWindow ?? null;
  const ringCap = schedule?.kind === 'fixed-loop'
    && typeof schedule.slidingSlotCount === 'number'
    && schedule.slidingSlotCount > 0
    && typeof slidingWindow === 'number'
    && Number.isInteger(slidingWindow)
    && slidingWindow > 0
    ? slidingWindow
    : null;
  if (chunkSize === null) {
    return ringCap !== null && ringCap < numTokens ? ringCap : null;
  }
  if (!Number.isInteger(chunkSize) || chunkSize <= 0) {
    throw new Error('inference.session.prefillTokenChunkSize must be null or a positive integer.');
  }
  const effectiveChunk = ringCap !== null ? Math.min(chunkSize, ringCap) : chunkSize;
  return effectiveChunk < numTokens ? effectiveChunk : null;
}

// A full-attention row reads every key up to its own, so a chunk of c tokens after p others reads
// c * (p + c / 2) keys: the later the chunk, the fewer tokens fit the budget. Only the position decides,
// never a clock, so a machine splits a prompt alike on every run.
/** @type {typeof import('./prefill-policy.js').resolvePrefillWorkChunk} */
export function resolvePrefillWorkChunk(state, numTokens, opts) {
  const budget = state.runtimeConfig?.inference?.session?.prefillChunkWork ?? null;
  // A token chunk size is somebody's choice and stands. Media embeddings are placed by their offset in
  // the whole prompt, so such a prompt stays whole.
  if (budget === null || resolveEffectivePrefillTokenChunkSize(state) != null
    || opts?.embeddingOverrides || opts?.embeddingInputSpan || opts?.multimodalBidirectionalSpan) {
    return null;
  }
  // Below this many rows other matmul kernels run, whose results differ in the last bits. Some
  // adaptive kernels switch at higher row or output-size thresholds, so on other models a chunk and
  // a whole prompt can still run different shaders. The last chunk also holds every row whose logits
  // the caller asked for.
  const minRows = Math.max(getKernelThresholdSnapshot().matmul.tiledPrefillMinRows, opts?._trailingLogitRows ?? 1);
  const position = state.currentSeqLen;
  const fits = Math.floor(Math.sqrt(position * position + 2 * budget) - position);
  const chunk = Math.min(Math.max(fits, minRows), numTokens - minRows);
  return fits >= numTokens || chunk < minRows ? null : chunk;
}

// call: { startPos, returnHidden } of this _prefill call. Under a token-chunk policy only
// calls that share KV with another chunk call bypass command batching: one continuing a
// sequence (startPos > 0) or a non-final chunk whose hidden output feeds the next. A prompt
// that fits one chunk runs as one direct call, the path chunked KV writes must match.
/** @type {typeof import('./prefill-policy.js').shouldDisablePrefillCommandBatching} */
export function shouldDisablePrefillCommandBatching(state, opts, multimodalBidirectionalSpan, call) {
  if (!Number.isSafeInteger(call?.startPos) || call.startPos < 0 || typeof call.returnHidden !== 'boolean') {
    throw new Error('shouldDisablePrefillCommandBatching requires the call { startPos, returnHidden }.');
  }
  if (
    opts?.disableCommandBatching === true
    || opts?.debug === true
    || (Array.isArray(opts?.debugLayers) && opts.debugLayers.length > 0)
  ) {
    return true;
  }
  // Paged routed experts support dependency-segmented recording only for
  // single-token decode. Prefill retains its explicit immediate chunk executor.
  if (state?.dopplerLoader?.getRoutedExpertPolicy?.()?.enabled === true) {
    return true;
  }
  if (state?.kvCache?.layout === 'bdpa-paged') {
    return true;
  }
  if (resolveEffectivePrefillTokenChunkSize(state) != null && (call.startPos > 0 || call.returnHidden)) {
    return true;
  }
  if (multimodalBidirectionalSpan == null) {
    return false;
  }
  if (state?.kvCache?.hasGPUCache?.() !== true) {
    return false;
  }
  return true;
}
