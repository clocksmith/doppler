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

// Thinking text is decoded on its own channel and handed to `onThinking` as it
// becomes stable. It never enters the answer text; without a callback it is not decoded.
/** @param {import('./generation-output.js').OutputTokenizer} tokenizer
 * @param {((text: string) => void) | null | undefined} onThinking
 * @param {import('./tokenizers/bundled/incremental-decoder.js').IncrementalTokenDecoder | null} [decoder] */
function createThinkingChannel(tokenizer, onThinking, decoder = null) {
  if (typeof onThinking !== 'function') return null;
  let current = decoder ?? tokenizer.createIncrementalDecoder();
  const emit = (/** @type {string} */ text) => { if (text) onThinking(text); };
  return {
    push(/** @type {number} */ tokenId) { emit(current.push(tokenId)); },
    // Ends one thinking block: its remaining bytes are emitted and the next block starts clean.
    close() { emit(current.finish()); current = tokenizer.createIncrementalDecoder(); },
    snapshot() { return current.snapshot?.() ?? null; },
    clone() { return createThinkingChannel(tokenizer, onThinking, current.clone?.() ?? null); },
  };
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
  if (options.inkling2Chat) {
    return createInkling2OutputDecoder(
      tokenizer,
      options.onPhase ?? undefined,
      createThinkingChannel(tokenizer, options.onThinking),
      options.promptTokenIds ?? null
    );
  }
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
  }, options?.onPhase ?? null, initialState === 'reasoning', createThinkingChannel(tokenizer, options?.onThinking));
}

/** @param {import('./generation-output.js').OutputTokenizer} tokenizer
 * @param {import('../config/reasoning-output.js').ReasoningOutputContract} contract
 * @param {readonly number[]} stopTokenIds
 * @param {import('./tokenizers/bundled/incremental-decoder.js').IncrementalTokenDecoder} raw
 * @param {import('./tokenizers/bundled/incremental-decoder.js').IncrementalTokenDecoder} visible
 * @param {import('./generation-output.js').ReasoningDecoderControl | null} control
 * @param {((phase: import('./generation-output.js').GenerationPhase) => void) | null} onPhase
 * @param {boolean} emitInitialThinking
 * @param {ReturnType<typeof createThinkingChannel>} [thinking]
 * @returns {import('./tokenizers/bundled/incremental-decoder.js').IncrementalTokenDecoder} */
function createReasoningDecoder(tokenizer, contract, stopTokenIds, raw, visible, control, onPhase = null, emitInitialThinking = false, thinking = null) {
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
      return { schema: 'doppler.reasoning-decoder-state/v1', ...controls(), raw: raw.snapshot(), visible: visible.snapshot(),
        ...(thinking ? { thinking: thinking.snapshot() } : {}) };
    },
    clone() {
      if (!raw.clone || !visible.clone) throw new Error('Decoder clone is unsupported.');
      return createReasoningDecoder(tokenizer, contract, stopTokenIds, raw.clone(), visible.clone(), controls(), onPhase, false, thinking?.clone() ?? null);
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
        thinking?.close();
        state = 'final';
        emitPhase('writing');
        return '';
      }
      if (stopTokenIds.includes(tokenId)) {
        if (state !== 'final') invalid('Generation stopped before its reasoning closing marker.');
        state = 'stopped';
        return '';
      }
      if (state === 'reasoning') {
        thinking?.push(tokenId);
        return '';
      }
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
      if (options.stopReason === 'max-tokens' || options.stopReason === 'context-limit' || options.stopReason === 'stop-sequence') {
        if (state === 'reasoning') thinking?.close();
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
  if (contract == null && !options.inkling2Chat) return String(tokenizer.decode(tokenIds, true, false));
  const decoder = createGenerationOutputDecoder(tokenizer, contract, stopTokenIds, options);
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
  const stopReason = options.getStopReason?.();
  const final = decoder.finish({ stopReason });
  if (final) {
    if (!emittedWriting) {
      emittedWriting = true;
      options.onPhase?.('writing');
    }
    yield final;
  }
  if (stopReason) options.onStopReason?.(stopReason);
}

// Token IDs in the Inkling 2 response protocol. End-of-message can occur
// several times before the model ends sampling.
const MARKERS = new Map([
  [200001, '<|message_model|>'],
  [200004, '<|content_text|>'],
  [200006, '<|content_model_end_sampling|>'],
  [200008, '<|content_thinking|>'],
  [200010, '<|end_message|>'],
]);

/** @param {readonly number[] | null | undefined} promptTokenIds
 * @returns {boolean} */
function isInkling2PrefilledTextPrompt(promptTokenIds) {
  return Array.isArray(promptTokenIds)
    && promptTokenIds.length >= 2
    && promptTokenIds[promptTokenIds.length - 2] === 200001
    && promptTokenIds[promptTokenIds.length - 1] === 200004;
}

/** @param {import('./generation-output.js').OutputTokenizer} tokenizer
 * @param {((phase: import('./generation-output.js').GenerationPhase) => void) | undefined} onPhase
 * @param {ReturnType<typeof createThinkingChannel>} [thinking]
 * @param {readonly number[] | null} [promptTokenIds]
 * @returns {import('./tokenizers/bundled/incremental-decoder.js').IncrementalTokenDecoder} */
function createInkling2OutputDecoder(tokenizer, onPhase = () => {}, thinking = null, promptTokenIds = null) {
  for (const [id, marker] of MARKERS) {
    if (tokenizer.decode([id], false, false) !== marker) {
      throw new Error('Inkling 2 output markers do not match the tokenizer.');
    }
  }
  let visible = tokenizer.createIncrementalDecoder();
  let prefilledText = isInkling2PrefilledTextPrompt(promptTokenIds);
  let state = prefilledText ? 'text' : 'between';
  let hasAnswer = false;
  let emittedWriting = false;
  let suppressedLateThinking = false;

  function invalid() {
    throw createDopplerError(ERROR_CODES.GENERATION_OUTPUT_INVALID, 'Invalid Inkling 2 text response boundary.');
  }

  return {
    configurePrompt(inputIds) {
      if (state === 'between' && !hasAnswer && isInkling2PrefilledTextPrompt(inputIds)) {
        prefilledText = true;
        state = 'text';
      }
    },
    push(tokenId) {
      if (state === 'between') {
        if (tokenId === 200001) state = 'header';
        else if (tokenId === 200006) state = 'stopped';
        else invalid();
        return '';
      }
      if (state === 'header') {
        if (tokenId === 200004) {
          state = 'text';
          emittedWriting = true;
          onPhase('writing');
        } else if (tokenId === 200008) {
          if (prefilledText && hasAnswer) {
            state = 'stopped';
            suppressedLateThinking = true;
            return '';
          }
          state = 'thinking';
          onPhase('thinking');
        } else {
          invalid();
        }
        return '';
      }
      if (state === 'stopped') {
        if (suppressedLateThinking) return '';
        invalid();
      }
      if (tokenId === 200010) {
        if (state === 'thinking') thinking?.close();
        const tail = state === 'text' ? visible.finish() : '';
        hasAnswer ||= tail.trim().length > 0;
        state = 'between';
        visible = tokenizer.createIncrementalDecoder();
        return tail;
      }
      if (MARKERS.has(tokenId)) invalid();
      if (state === 'thinking') {
        thinking?.push(tokenId);
        return '';
      }
      if (!emittedWriting) {
        emittedWriting = true;
        onPhase('writing');
      }
      const text = visible.push(tokenId);
      hasAnswer ||= text.trim().length > 0;
      return text;
    },
    pendingText() {
      return state === 'text' ? visible.pendingText() : '';
    },
    finish(options = {}) {
      if (options.stopReason === 'max-tokens' || options.stopReason === 'context-limit' || options.stopReason === 'stop-sequence') {
        if (state === 'thinking') thinking?.close();
        return state === 'text' ? visible.finish() : '';
      }
      if ((state !== 'between' && state !== 'stopped') || !hasAnswer) invalid();
      return '';
    },
  };
}

/** @param {import('./generation-output.js').DecodedTokenIdsPipeline} pipeline
 * @returns {number[]} */
function collectOutputStopTokens(pipeline) {
  /** @type {number[]} */
  const ids = [];
  for (const id of pipeline.modelConfig?.stopTokenIds ?? []) {
    if (Number.isSafeInteger(id)) ids.push(id);
  }
  const eos = pipeline.tokenizer?.getSpecialTokens?.()?.eos;
  if (typeof eos === 'number' && Number.isSafeInteger(eos)) ids.push(eos);
  return ids;
}

/** @param {import('./generation-output.js').DecodedTokenIdsPipeline['tokenizer']} tokenizer
 * @returns {boolean} */
function supportsIncrementalOutputDecoder(tokenizer) {
  if (typeof tokenizer?.createIncrementalDecoder !== 'function') return false;
  if ('backend' in tokenizer) return typeof tokenizer.backend?.createIncrementalDecoder === 'function';
  return true;
}

/** @type {import('./generation-output.js').generateDecodedTokenIds} */
export async function generateDecodedTokenIds(pipeline, prompt, executionOptions) {
  const userOnToken = typeof executionOptions.onToken === 'function' ? executionOptions.onToken : null;
  const userOnPhase = typeof executionOptions.onPhase === 'function' ? executionOptions.onPhase : null;
  const userOnThinking = typeof executionOptions.onThinking === 'function' ? executionOptions.onThinking : null;
  let thinkingText = '';
  const onThinking = userOnThinking ? (/** @type {string} */ text) => { thinkingText += text; userOnThinking(text); } : undefined;
  const tokenizer = pipeline?.tokenizer;
  if ((userOnToken === null && userOnPhase === null && userOnThinking === null) || !tokenizer || !supportsIncrementalOutputDecoder(tokenizer)) {
    // Thinking is decoded here, never by the pipeline; options pass through unchanged without it.
    const result = await pipeline.generateTokenIds(prompt, userOnThinking ? { ...executionOptions, onThinking: undefined } : executionOptions);
    const inputTokenIds = Array.isArray(result?.inputTokenIds) ? Array.from(result.inputTokenIds, Number) : null;
    const tokenIds = Array.from(result?.tokenIds || [], Number);
    const stats = /** @type {Record<string, unknown> | null} */ (result?.stats || pipeline.getStats?.() || null);
    if (!tokenizer || typeof tokenizer.decode !== 'function') {
      throw new Error('Loaded Doppler pipeline does not expose tokenizer.decode().');
    }
    const outputText = decodeGenerationOutput(
      tokenizer,
      pipeline.modelConfig?.reasoningOutput,
      collectOutputStopTokens(pipeline),
      tokenIds,
      true,
      /** @type {string | null | undefined} */ (stats?.stopReason) ?? pipeline.getStats?.()?.stopReason,
      { promptTokenIds: inputTokenIds, onThinking,
        inkling2Chat: pipeline.modelConfig?.chatTemplateType === 'inkling2' && executionOptions.useChatTemplate && !executionOptions.inputIds }
    );
    return { inputTokenIds, tokenIds, stats, outputText, ...(onThinking ? { thinkingText } : {}) };
  }
  /** @type {import('./generation-output.js').GenerationPhase | null} */
  let lastPhase = null;
  /** @param {import('./generation-output.js').GenerationPhase} phase */
  const emitPhase = (phase) => {
    if (!userOnPhase || lastPhase === phase) return;
    lastPhase = phase;
    userOnPhase(phase);
  };
  const inkling2Chat = Boolean(
    pipeline.modelConfig?.chatTemplateType === 'inkling2' && executionOptions.useChatTemplate && !executionOptions.inputIds
  );
  const decoder = createGenerationOutputDecoder(
    tokenizer,
    pipeline.modelConfig?.reasoningOutput,
    collectOutputStopTokens(pipeline),
    { onPhase: userOnPhase ? emitPhase : undefined, onThinking, inkling2Chat }
  );
  let emittedWriting = false;
  let streamedText = '';
  let streamedTokens = 0;
  const result = await pipeline.generateTokenIds(prompt, {
    ...executionOptions,
    onPhase: undefined,
    ...(userOnThinking ? { onThinking: undefined } : {}),
    _onPrefillStart: () => emitPhase('preparing'),
    _onPromptTokenIds: (/** @type {readonly number[]} */ ids) => decoder.configurePrompt?.(ids),
    onToken: (/** @type {number} */ tokenId) => {
      const delta = decoder.push(tokenId);
      streamedTokens += 1;
      if (delta) {
        if (!emittedWriting) {
          emittedWriting = true;
          emitPhase('writing');
        }
        streamedText += delta;
      }
      userOnToken?.(tokenId, delta);
    },
  });
  const inputTokenIds = Array.isArray(result?.inputTokenIds) ? Array.from(result.inputTokenIds, Number) : null;
  const tokenIds = Array.from(result?.tokenIds || [], Number);
  const stats = /** @type {Record<string, unknown> | null} */ (result?.stats || pipeline.getStats?.() || null);
  let outputText;
  if (streamedTokens > 0 && streamedTokens === tokenIds.length) {
    const tail = decoder.finish({ stopReason: /** @type {string | null | undefined} */ (stats?.stopReason) ?? pipeline.getStats?.()?.stopReason });
    if (tail) {
      if (!emittedWriting) {
        emittedWriting = true;
        emitPhase('writing');
      }
      streamedText += tail;
    }
    outputText = streamedText;
  } else {
    if (typeof tokenizer.decode !== 'function') {
      throw new Error('Loaded Doppler pipeline does not expose tokenizer.decode().');
    }
    outputText = decodeGenerationOutput(
      tokenizer,
      pipeline.modelConfig?.reasoningOutput,
      collectOutputStopTokens(pipeline),
      tokenIds,
      true,
      /** @type {string | null | undefined} */ (stats?.stopReason) ?? pipeline.getStats?.()?.stopReason,
      { promptTokenIds: inputTokenIds, inkling2Chat, onThinking }
    );
  }
  return { inputTokenIds, tokenIds, stats, outputText, ...(onThinking ? { thinkingText } : {}) };
}
