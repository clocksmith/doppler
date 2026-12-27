import assert from 'node:assert/strict';
import { installNodeFileFetchShim } from '../../src/tooling/node-file-fetch.js';
import { createDopplerConfig } from '../../src/config/schema/index.js';
import { setDevice } from '../../src/gpu/device.js';

installNodeFileFetchShim();
const { _runDecodeLoop } = await import("../../src/inference/pipelines/text/generator/decode/decode-runtime.js");

// Synthetic token production exercises the actual decode-loop ownership boundary.
// The terminal token belongs to the transcript; tokens after it never do.
setDevice({ features: new Set(), limits: { maxStorageBufferBindingSize: 1048576,
  maxBufferSize: 1048576, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupStorageSize: 16384 },
queue: { submit() {} }, createBuffer() { return { destroy() {} }; }, createBindGroup() { return {}; } }, { platformConfig: null });
try {
  for (const stop of [9, 8]) {
    for (const batchSize of [1, 4]) {
      const runtimeConfig = createDopplerConfig().runtime;
      const ids = [1];
      const callbacks = [];
      const state = { useGPU: true, modelConfig: { hiddenSize: 4, numLayers: 1, layerTypes: ['full_attention'] },
        runtimeConfig, weights: new Map(), kvCache: { layout: 'contiguous' }, currentSeqLen: 1,
        batchingStats: {}, stats: {}, tokenizer: { getSpecialTokens: () => ({ eos: 9, pad: 0 }) } };
      let step = 0;
      const pipeline = { _state: state, _hasFinitenessFallbackWindow: () => false,
        _consumeFinitenessFallbackToken() {}, _shouldUseFinitenessFallback: () => false,
        _recordStopReason(reason, tokenId) { state.stats.stopReason = reason; state.stats.stopTokenId = tokenId; },
        async _generateNTokensGPU() { return { tokens: [2, stop, 7], actualCount: 3 }; },
        async _decodeNextTokenViaLogits() { return [2, stop][step++]; } };
      const opts = { maxTokens: 6, stopSequences: [], suppressTokenIds: [], speculation: null,
        executionPlan: { batchSize, readbackInterval: 1, disableMultiTokenDecode: false,
          disableCommandBatching: false, maxBatchDecodeTokens: null, activationDtype: 'f32' } };
      const emitted = [];
      for await (const token of _runDecodeLoop.call(pipeline, ids, opts,
        { onToken: token => callbacks.push(token) }, { stopTokenIds: [8], eosToken: 9,
          stopSequenceStart: 0, decodeToken: String, emitMode: 'token' })) emitted.push(token);
      assert.deepEqual(emitted, [2, stop], `batchSize=${batchSize}, stop=${stop}`);
      assert.deepEqual(callbacks, emitted);
      assert.deepEqual(ids, [1, 2, stop]);
      assert.equal(state.stats.stopReason, 'stop-token');
      assert.equal(state.stats.stopTokenId, stop);
      assert.equal(state.stats.tokensGenerated, 3);
      assert.equal(state.stats.decodeTokens, 2);
    }
  }
  // A stop sequence that completes inside a batch ends the transcript at that token,
  // exactly as it does when tokens arrive one at a time.
  for (const batchSize of [1, 4]) {
    const ids = [1];
    const batches = [];
    const state = { useGPU: true, modelConfig: { hiddenSize: 4, numLayers: 1, layerTypes: ['full_attention'] },
      runtimeConfig: createDopplerConfig().runtime, weights: new Map(), kvCache: { layout: 'contiguous' }, currentSeqLen: 1,
      batchingStats: {}, stats: {}, tokenizer: { getSpecialTokens: () => ({ eos: 99, pad: 0 }),
        decode: tokens => tokens.map(token => `[${token}]`).join('') } };
    let next = 2;
    const pipeline = { _state: state, _hasFinitenessFallbackWindow: () => false,
      _consumeFinitenessFallbackToken() {}, _shouldUseFinitenessFallback: () => false,
      _recordStopReason(reason, tokenId) { state.stats.stopReason = reason; state.stats.stopTokenId = tokenId; },
      async _generateNTokensGPU(_last, count) {
        return { tokens: Array.from({ length: count }, () => next++), actualCount: count };
      },
      async _decodeNextTokenViaLogits() { return next++; } };
    const opts = { maxTokens: 12, stopSequences: ['[3]'], suppressTokenIds: [], speculation: null,
      executionPlan: { batchSize, readbackInterval: 1, disableMultiTokenDecode: false,
        disableCommandBatching: false, maxBatchDecodeTokens: null, activationDtype: 'f32' } };
    const emitted = [];
    for await (const token of _runDecodeLoop.call(pipeline, ids, opts,
      { onBatch: batch => batches.push(batch.map(entry => entry.id)) }, { stopTokenIds: [], eosToken: 99,
        stopSequenceStart: 1, decodeToken: String, emitMode: 'token' })) emitted.push(token);
    assert.deepEqual(emitted, [2, 3], `stop sequence, batchSize=${batchSize}`);
    assert.deepEqual(ids, [1, 2, 3]);
    assert.equal(state.stats.stopReason, 'stop-sequence');
    assert.equal(state.stats.stopTokenId, 3);
    if (batchSize > 1) assert.deepEqual(batches, [[2, 3]]);
  }
  // A stop sequence that ends inside a multi-character token (with trailing text
  // in the same token) also ends generation on both single-token and batched paths,
  // and matches stoppingReason() parity.
  const { stoppingReason } = await import('../../src/inference/generation-step.js');
  assert.equal(
    stoppingReason(5, 1, { maxTokens: 10, stopSequences: ['[3]'] }, { eosTokenId: 99, stopTokenIds: [] }, () => 'ok[3]tail'),
    'stop-sequence',
  );
  for (const batchSize of [1, 4]) {
    const ids = [1];
    const state = { useGPU: true, modelConfig: { hiddenSize: 4, numLayers: 1, layerTypes: ['full_attention'] },
      runtimeConfig: createDopplerConfig().runtime, weights: new Map(), kvCache: { layout: 'contiguous' }, currentSeqLen: 1,
      batchingStats: {}, stats: {}, tokenizer: { getSpecialTokens: () => ({ eos: 99, pad: 0 }),
        decode: tokens => tokens.map(token => (token === 3 ? '[3]tail' : `[${token}]`)).join('') } };
    let next = 2;
    const pipeline = { _state: state, _hasFinitenessFallbackWindow: () => false,
      _consumeFinitenessFallbackToken() {}, _shouldUseFinitenessFallback: () => false,
      _recordStopReason(reason, tokenId) { state.stats.stopReason = reason; state.stats.stopTokenId = tokenId; },
      async _generateNTokensGPU(_last, count) {
        return { tokens: Array.from({ length: count }, () => next++), actualCount: count };
      },
      async _decodeNextTokenViaLogits() { return next++; } };
    const opts = { maxTokens: 12, stopSequences: ['[3]'], suppressTokenIds: [], speculation: null,
      executionPlan: { batchSize, readbackInterval: 1, disableMultiTokenDecode: false,
        disableCommandBatching: false, maxBatchDecodeTokens: null, activationDtype: 'f32' } };
    const emitted = [];
    for await (const token of _runDecodeLoop.call(pipeline, ids, opts, {}, { stopTokenIds: [], eosToken: 99,
      stopSequenceStart: 1, decodeToken: String, emitMode: 'token' })) emitted.push(token);
    assert.deepEqual(emitted, [2, 3], `mid-token stop sequence, batchSize=${batchSize}`);
    assert.equal(state.stats.stopReason, 'stop-sequence');
    assert.equal(state.stats.stopTokenId, 3);
  }
  // Every way through the loop decides alike: a stop token outranks a stop sequence, and
  // both outrank a token budget that ends on the same token.
  const self = { mode: 'self', tokens: 1 };
  for (const [stopTokenIds, sequence, maxTokens, emittedTokens, reason] of [
    [[], '[2]', 12, [2], 'stop-sequence'],
    [[], '[2]', 2, [2], 'stop-sequence'],
    [[2], '[2]', 12, [2], 'stop-token'],
    [[2], '[2]', 2, [2], 'stop-token'],
    [[], '[3]', 3, [2, 3], 'stop-sequence'],
    [[3], '[3]', 3, [2, 3], 'stop-token'],
    [[], '[9]', 3, [2, 3], 'max-tokens'],
  ]) {
    for (const [path, batchSize, failures, speculation] of [
      ['single', 1, 0, null], ['batch', 4, 0, null], ['single after a failed batch', 4, 1, null], ['self', 1, 0, self],
    ]) {
      const state = { useGPU: true, modelConfig: { hiddenSize: 4, numLayers: 1, layerTypes: ['full_attention'] },
        runtimeConfig: createDopplerConfig().runtime, weights: new Map(), kvCache: { layout: 'contiguous' }, currentSeqLen: 1,
        batchingStats: {}, stats: {}, tokenizer: { getSpecialTokens: () => ({ eos: 99, pad: 0 }),
          decode: tokens => tokens.map(token => `[${token}]`).join('') } };
      let next = 2, failuresLeft = failures;
      const pipeline = { _state: state, _hasFinitenessFallbackWindow: () => false,
        _consumeFinitenessFallbackToken() {}, _shouldUseFinitenessFallback: () => false,
        _recordStopReason(stopReason, stopTokenId) { Object.assign(state.stats, { stopReason, stopTokenId }); },
        async _generateNTokensGPU(_last, count) {
          if (failuresLeft-- > 0) throw new Error('batch failed');
          return { tokens: Array.from({ length: count }, () => next++), actualCount: count };
        },
        async _decodeNextTokenViaLogits() { return next++; } };
      const opts = { maxTokens, stopSequences: [sequence], suppressTokenIds: [], speculation,
        executionPlan: { batchSize, readbackInterval: 1, disableMultiTokenDecode: false,
          disableCommandBatching: false, maxBatchDecodeTokens: null, activationDtype: 'f32' } };
      const emitted = [];
      for await (const token of _runDecodeLoop.call(pipeline, [1], opts, {}, { stopTokenIds, eosToken: 99,
        stopSequenceStart: 1, decodeToken: String, emitMode: 'token' })) emitted.push(token);
      const label = `${path}: stop ids [${stopTokenIds}], sequence ${sequence}, budget ${maxTokens}`;
      assert.deepEqual(emitted, emittedTokens, label);
      assert.equal(state.stats.stopReason, reason, label);
      assert.equal(state.stats.stopTokenId, reason === 'max-tokens' ? undefined : emittedTokens.at(-1), label);
    }
  }
  // A one-token budget is fulfilled by prefill without any decode invocation.
  const state = { useGPU: false, modelConfig: { hiddenSize: 4, numLayers: 1 },
    runtimeConfig: createDopplerConfig().runtime, weights: new Map(), stats: {}, batchingStats: {} };
  const pipeline = { _state: state, _hasFinitenessFallbackWindow: () => false,
    _recordStopReason(reason) { state.stats.stopReason = reason; } };
  const opts = { maxTokens: 1, stopSequences: [], suppressTokenIds: [], speculation: null,
    executionPlan: { batchSize: 1, readbackInterval: 1, disableMultiTokenDecode: true,
      disableCommandBatching: true, maxBatchDecodeTokens: null, activationDtype: 'f32' } };
  for await (const token of _runDecodeLoop.call(pipeline, [1], opts, {},
    { stopTokenIds: [], eosToken: 9, stopSequenceStart: 0, decodeToken: String, emitMode: 'token' })) {
    assert.fail(`Unexpected decode token ${token}`);
  }
  assert.equal(state.stats.tokensGenerated, 1);
  assert.equal(state.stats.decodeTokens, 0);
  assert.equal(state.stats.stopReason, 'max-tokens');
} finally { setDevice(null); }
console.log('generator-stop-token-parity.test: ok');
