import { MixedGeometryKVCache } from "../../../../kv-cache/mixed-geometry.js";
import { SlidingWindowKVCache } from "../../../../kv-cache/sliding-window.js";
import { isFixedLoopPipelineState, withLoopSequenceTransaction } from "../../loop/loop-transaction.js";
import { checkpointLinearAttentionRuntime } from "../../linear-attention/state-checkpoint.js";

/** @type {import('./speculative-runtime.js').lookupDraft} */
export function lookupDraft(context, maxTokens, maxMatchTokens, minMatchTokens) {
  if (!Number.isSafeInteger(maxTokens) || maxTokens < 1 || !Number.isSafeInteger(maxMatchTokens) || maxMatchTokens < 1
    || !Number.isSafeInteger(minMatchTokens) || minMatchTokens < 1 || minMatchTokens > maxMatchTokens) {
    throw new Error('Draft lookup requires positive token and match bounds.');
  }
  for (let length = Math.min(maxMatchTokens, context.length - 1); length >= minMatchTokens; length--) {
    const tail = context.length - length;
    for (let start = tail - 1; start >= 0; start--) {
      let matched = true;
      for (let j = 0; j < length; j++) if (context[start + j] !== context[tail + j]) { matched = false; break; }
      if (matched) return context.slice(start + length, Math.min(context.length, start + length + maxTokens));
    }
  }
  return [];
}


/** @type {import('./speculative-runtime.js').assertSpeculativeCapability} */
export function assertSpeculativeCapability(state, options) {
  const config = state.modelConfig, cache = state.kvCache;
  const fixedLoop = isFixedLoopPipelineState(state);
  if (!config || !cache || !state.linearAttentionRuntime || cache.layout !== 'contiguous' || state.convLayerStates.size
    || cache instanceof SlidingWindowKVCache
    || (cache instanceof MixedGeometryKVCache && !fixedLoop && cache.layerSpecs.some(layer => layer.layout === 'ring'))
    || (fixedLoop && state.linearAttentionRuntime.layers.size > 0)
    || (config.useMoE && !fixedLoop) || config.numKvSharedLayers > 0 || state.modelPartition
    || options.temperature !== 0 || typeof options.logitMaskFn === 'function') {
    throw new Error('Draft verification requires greedy whole-model execution with contiguous state and no shared KV or independent convolution.');
  }
}

/** Target verification owns tentative recurrent state until acceptance settles.
 * Fixed-loop sessions journal ring rows and convolution history together.
 * @type {import('./speculative-runtime.js').verifySpeculativeTokens} */
export async function verifySpeculativeTokens(generator, context, proposal, options, signal, shouldStop) {
  const state = generator._state, cache = state.kvCache, config = state.modelConfig;
  signal?.throwIfAborted();
  assertSpeculativeCapability(state, options);
  if (!config || !cache || !state.linearAttentionRuntime) throw new Error('Target state is not loaded.');
  if (!proposal.length || context.length !== state.currentSeqLen + 1
    || proposal.some(token => !Number.isSafeInteger(token) || token < 0 || token >= config.vocabSize)) {
    throw new Error('Draft proposal does not match the target cursor or vocabulary.');
  }
  const inputs = [context[context.length - 1], ...proposal];
  if (state.currentSeqLen + inputs.length > cache.maxSeqLen) {
    throw new Error('Draft verification exceeds the configured contiguous cache capacity.');
  }
  /** @param {import('../../loop/loop-transaction.js').LoopTransactionOptions} scoped */
  const score = async (scoped = {}) => {
    signal?.throwIfAborted();
    const rows = await generator._prefill(inputs, { ...options, ...scoped, _returnAllLogits: true });
    signal?.throwIfAborted();
    if (!(rows instanceof Float32Array) || rows.length !== inputs.length * config.vocabSize) {
      throw new Error('Target verification requires one full logit row per proposed input.');
    }
    const tokens = [], history = [...context];
    let accepted = 0;
    for (let row = 0; row < inputs.length; row++) {
      const token = generator._sampleNextTokenFromLogits(rows.subarray(row * config.vocabSize, (row + 1) * config.vocabSize), history, options);
      history.push(token); tokens.push(token);
      if (row < proposal.length && token === proposal[row]) accepted++;
      if (shouldStop(history, token) || row === proposal.length || token !== proposal[row]) break;
    }
    return { tokens, accepted };
  };

  if (isFixedLoopPipelineState(state)) {
    const replay = Object.assign(new Error('Replay the committed prefix after restoring fixed-loop state.'), {
      result: /** @type {{tokens: number[], accepted: number} | null} */ (null),
    });
    try {
      return await withLoopSequenceTransaction(state, { ...options, signal }, async scoped => {
        const result = await score(scoped);
        if (result.tokens.length < inputs.length) {
          replay.result = result;
          throw replay;
        }
        return result;
      }, { tokens: inputs.length });
    } catch (error) {
      const result = replay.result;
      if (error !== replay || !result) throw error;
      const committed = inputs.slice(0, result.tokens.length);
      await withLoopSequenceTransaction(state, { ...options, signal }, scoped =>
        generator._prefill(committed, { ...options, ...scoped }), { tokens: committed.length });
      return result;
    }
  }

  const sequence = state.currentSeqLen;
  const snapshot = await checkpointLinearAttentionRuntime(state.linearAttentionRuntime);
  const restore = async () => {
    await snapshot.restore();
    cache.truncate(sequence); state.currentSeqLen = sequence;
  };
  try {
    const { tokens, accepted } = await score();
    if (tokens.length < inputs.length) {
      await restore();
      // Replay only the accepted prefix; rejected recurrent updates are never published.
      await generator._prefill(inputs.slice(0, tokens.length), options);
    }
    signal?.throwIfAborted();
    return { tokens, accepted };
  } catch (error) {
    try { await restore(); }
    catch (settlement) { throw new AggregateError([error, settlement], 'Draft verification and state recovery failed.'); }
    throw error;
  } finally {
    snapshot.close();
  }
}
