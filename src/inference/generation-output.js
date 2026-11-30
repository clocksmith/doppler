import { validateReasoningOutput } from '../config/reasoning-output.js';
import { createDopplerError, ERROR_CODES } from '../errors/doppler-error.js';

export const GENERATION_PHASES = Object.freeze(['preparing', 'thinking', 'writing']);

/** @param {import('./generation-output.js').OutputTokenizer} tokenizer
 * @param {import('../config/reasoning-output.js').ReasoningOutputContract} contract
 * @param {readonly number[] | null | undefined} promptTokenIds
 * @returns {'opening' | 'reasoning' | 'final'} */
function resolveInitialReasoningState(tokenizer, contract, promptTokenIds) {
  if (!Array.isArray(promptTokenIds) || promptTokenIds.length === 0) return 'opening';
  const lastOpen = promptTokenIds.lastIndexOf(contract.openingToken.id);
  if (lastOpen < 0) return 'opening';
  const lastClose = promptTokenIds.lastIndexOf(contract.closingToken.id);
  if (lastOpen > lastClose) return 'reasoning';
  const trailing = promptTokenIds.slice(lastClose + 1);
  if (trailing.length === 0 || tokenizer.decode(trailing, false, false).trim().length === 0) {
    return 'final';
  }
  return 'opening';
}

/** @type {import('./generation-output.js').validateGenerationOutputTokenizer} */
export function validateGenerationOutputTokenizer(tokenizer, outputContract, stopTokenIds = []) {
  const contract = validateReasoningOutput(outputContract);
  if (contract == null) return contract;
  for (const marker of [contract.openingToken, contract.closingToken]) {
    if (tokenizer.decode([marker.id], false, false) !== marker.text || stopTokenIds.includes(marker.id)) {
      throw new Error('reasoningOutput markers do not match the tokenizer or overlap stop tokens.');
    }
  }
  if (typeof tokenizer.createRawIncrementalDecoder !== 'function') {
    throw new Error('reasoningOutput requires a tokenizer with raw incremental decoding.');
  }
  return contract;
}

/** @type {import('./generation-output.js').createGenerationOutputDecoder} */
export function createGenerationOutputDecoder(tokenizer, outputContract, stopTokenIds = [], options = {}) {
  const contract = validateGenerationOutputTokenizer(tokenizer, outputContract, stopTokenIds);
  if (contract == null) return tokenizer.createIncrementalDecoder();
  const raw = tokenizer.createRawIncrementalDecoder?.();
  if (!raw) throw new Error('reasoningOutput requires raw incremental decoding.');
  const visible = tokenizer.createIncrementalDecoder();
  const initialState = resolveInitialReasoningState(tokenizer, contract, options?.promptTokenIds);
  return createReasoningDecoder(tokenizer, contract, [...stopTokenIds], raw, visible, {
    state: initialState,
    rawCharacters: 0,
    rawTokens: 0,
    finalCharacters: 0,
    closed: false,
    hasFinalContent: false,
    lastPhase: null,
  }, options?.onPhase ?? null, initialState === 'reasoning');
}

/** @param {import('./generation-output.js').OutputTokenizer} tokenizer
 * @param {import('../config/reasoning-output.js').ReasoningOutputContract} contract
 * @param {readonly number[]} stopTokenIds
 * @param {import('./tokenizers/bundled/incremental-decoder.js').IncrementalTokenDecoder} raw
 * @param {import('./tokenizers/bundled/incremental-decoder.js').IncrementalTokenDecoder} visible
 * @param {import('./generation-output.js').ReasoningDecoderControl | null} control
 * @param {((phase: import('./generation-output.js').GenerationPhase) => void) | null} onPhase
 * @param {boolean} emitInitialThinking
 * @returns {import('./tokenizers/bundled/incremental-decoder.js').IncrementalTokenDecoder} */
function createReasoningDecoder(tokenizer, contract, stopTokenIds, raw, visible, control, onPhase = null, emitInitialThinking = false) {
  let state = control?.state ?? 'opening';
  let rawCharacters = control?.rawCharacters ?? 0;
  let rawTokens = control?.rawTokens ?? 0;
  let finalCharacters = control?.finalCharacters ?? 0;
  let closed = control?.closed ?? false;
  let hasFinalContent = control?.hasFinalContent ?? false;
  let lastPhase = control?.lastPhase ?? null;
  /** @param {import('./generation-output.js').GenerationPhase} phase */
  function emitPhase(phase) {
    if (lastPhase === phase) return;
    lastPhase = phase;
    onPhase?.(phase);
  }
  if (emitInitialThinking) emitPhase('thinking');
  const controls = () => ({ state, rawCharacters, rawTokens, finalCharacters, closed, hasFinalContent, lastPhase });
  /** @param {string} message */
  function invalid(message) {
    state = 'failed';
    throw createDopplerError(ERROR_CODES.GENERATION_OUTPUT_INVALID, message);
  }
  return {
    configurePrompt(promptTokenIds) {
      if (rawTokens > 0 || closed || state === 'failed' || state === 'stopped') return;
      state = resolveInitialReasoningState(tokenizer, contract, promptTokenIds);
      if (state === 'reasoning') emitPhase('thinking');
    },
    snapshot() {
      if (!raw.snapshot || !visible.snapshot) throw new Error('Decoder snapshot is unsupported.');
      return { schema: 'doppler.reasoning-decoder-state/v1', ...controls(), raw: raw.snapshot(), visible: visible.snapshot() };
    },
    clone() {
      if (!raw.clone || !visible.clone) throw new Error('Decoder clone is unsupported.');
      return createReasoningDecoder(tokenizer, contract, stopTokenIds, raw.clone(), visible.clone(), controls(), onPhase, false);
    },
    push(tokenId) {
      if (closed || state === 'failed' || state === 'stopped') invalid('Generation output is already settled.');
      rawCharacters += raw.push(tokenId).length;
      rawTokens++;
      if (state === 'opening') {
        if (tokenId !== contract.openingToken.id) invalid('Generation did not begin with its declared reasoning marker.');
        state = 'reasoning';
        emitPhase('thinking');
        return '';
      }
      if (tokenId === contract.openingToken.id) invalid('Generation repeated its reasoning opening marker.');
      if (tokenId === contract.closingToken.id) {
        if (state !== 'reasoning') invalid('Generation repeated its reasoning closing marker.');
        state = 'final';
        emitPhase('writing');
        return '';
      }
      if (stopTokenIds.includes(tokenId)) {
        if (state !== 'final') invalid('Generation stopped before its reasoning closing marker.');
        state = 'stopped';
        return '';
      }
      if (state === 'reasoning') return '';
      const text = visible.push(tokenId);
      finalCharacters += text.length;
      hasFinalContent ||= text.trim().length > 0;
      if (text) emitPhase('writing');
      return text;
    },
    pendingText() { return state === 'final' ? visible.pendingText() : ''; },
    getUsage() { return { rawCharacters: rawCharacters + (closed ? 0 : raw.pendingText().length), rawTokens, finalCharacters, state }; },
    finish(options = {}) {
      if (closed || state === 'failed') invalid('Generation output is already settled.');
      rawCharacters += raw.finish().length;
      closed = true;
      if (options.stopReason === 'max-tokens' || options.stopReason === 'stop-sequence') {
        const text = state === 'final' ? visible.finish() : '';
        finalCharacters += text.length;
        state = 'truncated';
        if (text) emitPhase('writing');
        return text;
      }
      if (state !== 'final' && state !== 'stopped') invalid('Generation ended without its reasoning closing marker.');
      const text = visible.finish();
      finalCharacters += text.length;
      hasFinalContent ||= text.trim().length > 0;
      if (!hasFinalContent) invalid('Generation ended without a final answer.');
      if (text) emitPhase('writing');
      return text;
    },
  };
}

/** @type {import('./generation-output.js').decodeGenerationOutput} */
export function decodeGenerationOutput(tokenizer, contract, stopTokenIds, tokenIds, complete = true, stopReason = null, options = {}) {
  if (contract == null) return String(tokenizer.decode(tokenIds, true, false));
  const decoder = createGenerationOutputDecoder(tokenizer, contract, stopTokenIds, { promptTokenIds: options?.promptTokenIds });
  let text = '';
  for (const tokenId of tokenIds) text += decoder.push(tokenId);
  return text + (complete ? decoder.finish({ stopReason }) : decoder.pendingText());
}

// The caller owns the raw iterator and its execution resources. Early return or
// abort discards decoder state; only ordinary completion validates the boundary.
/** @type {import('./generation-output.js').decodeGenerationStream} */
export async function* decodeGenerationStream(tokens, decoder, options = {}) {
  let emittedWriting = false;
  for await (const tokenId of tokens) {
    options.signal?.throwIfAborted();
    const text = decoder.push(tokenId);
    if (text) {
      if (!emittedWriting) {
        emittedWriting = true;
        options.onPhase?.('writing');
      }
      yield text;
    }
    options.signal?.throwIfAborted();
    options.onToken?.(tokenId, text);
  }
  options.signal?.throwIfAborted();
  const final = decoder.finish({ stopReason: options.getStopReason?.() });
  if (final) {
    if (!emittedWriting) {
      emittedWriting = true;
      options.onPhase?.('writing');
    }
    yield final;
  }
}
