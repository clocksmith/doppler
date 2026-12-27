import assert from 'node:assert/strict';
import { buildAttentionDispatchParams, resolveKVCacheState } from '../../src/inference/pipelines/text/attention/dispatch-params.js';

// The keys that the shader can reach for each query: the bound range of the cache, cut by the causal
// rule and by the window it is given. They must be the ones the model's rule names.
const WINDOW = 4;
const buffer = { size: 1 << 20 };
const cacheOf = (layout, seqLen) => ({
  kvDtype: 'f16', hasGPUCache: () => true,
  getGPUBuffers: () => ({ keysGPU: buffer, valuesGPU: buffer, layout, seqLen }),
});

function reachedKeys({ startPos, numTokens, layerType, layout = 'contiguous' }) {
  const total = startPos + numTokens;
  const state = { kvCache: cacheOf(layout, layout === 'ring' ? Math.min(total, WINDOW) : total) };
  const tensor = { buffer, dtype: 'f32' };
  const kvState = resolveKVCacheState(state, 0, tensor, tensor, startPos, numTokens);
  const config = { layerIdx: 0, numTokens, slidingWindow: WINDOW, layerType, headDim: 8, numKVHeads: 1 };
  const { effectiveSlidingWindow } = buildAttentionDispatchParams(config, state, tensor, tensor, kvState);
  return Array.from({ length: numTokens }, (_, i) => {
    const query = kvState.startPosForMask + i;
    return Array.from({ length: kvState.kvLenForAttention }, (_unused, key) => kvState.kvStart + key)
      .filter((key) => key <= query && (!effectiveSlidingWindow || query - key < effectiveSlidingWindow));
  });
}

for (const [startPos, numTokens] of [[0, 3], [0, 4], [0, 5], [0, 12], [3, 1], [9, 1], [6, 5], [2, 9]]) {
  for (const layerType of ['sliding_attention', 'full_attention', undefined]) {
    const windowed = layerType !== 'full_attention';
    const expected = Array.from({ length: numTokens }, (_, i) => {
      const query = startPos + i;
      const first = windowed ? Math.max(0, query - WINDOW + 1) : 0;
      return Array.from({ length: query - first + 1 }, (_unused, key) => first + key);
    });
    assert.deepEqual(reachedKeys({ startPos, numTokens, layerType }), expected, `${numTokens} tokens from ${startPos}, ${layerType}`);
  }
}

// A ring of one window serves single tokens, and refuses a longer prefill that runs past it.
assert.deepEqual(reachedKeys({ startPos: 9, numTokens: 1, layerType: 'sliding_attention', layout: 'ring' }), [[6, 7, 8, 9]]);
assert.throws(() => reachedKeys({ startPos: 0, numTokens: 5, layerType: 'sliding_attention', layout: 'ring' }), /ring KV cache of 4 rows cannot serve a prefill of 5 tokens/);
console.log('sliding-window-keys: ok');
