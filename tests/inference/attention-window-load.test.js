import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { validateRequiredInferenceFields } from '../../src/inference/pipelines/text/config.js';
import { assertAttentionWindowShaders } from '../../src/inference/pipelines/text/attention/window-shaders.js';
import { buildAttentionDispatchParams } from '../../src/inference/pipelines/text/attention/dispatch-params.js';

// The manifest must say that a window reaches both ways, and only where that is possible.
const { inference } = JSON.parse(readFileSync(new URL(
  '../../src/config/conversion/embeddinggemma/google-embeddinggemma-300m-q4k-ehf16-af32.json', import.meta.url), 'utf8'));
const validate = (attention) => validateRequiredInferenceFields(
  { ...structuredClone(inference), attention: { ...inference.attention, ...attention } }, 'm');
validate({});
validate({ slidingWindow: null, slidingWindowSides: null });
validate({ causal: true, slidingWindowSides: null });
validate({ causal: true, slidingWindowSides: 'past' });
for (const [attention, message] of [
  [{ slidingWindowSides: undefined }, /must be "both" for a model that is not causal/],
  [{ slidingWindowSides: 'past' }, /must be "both" for a model that is not causal/],
  [{ causal: true }, /contradicts attention\.causal=true/],
  [{ slidingWindow: null }, /slidingWindowSides needs attention\.slidingWindow/],
  [{ slidingWindowSides: 'left' }, /must be null, "past" or "both"/],
]) assert.throws(() => validate(attention), message, JSON.stringify(attention));

// The load refuses unless every shader of a windowed layer can cut both sides.
const path = (prefill, decode = prefill) => ({
  id: `${prefill}:${decode}`,
  prefill: { steps: prefill ? [{ op: 'attention', kernel: prefill, entry: 'main' }] : [] },
  decode: { steps: decode ? [{ op: 'attention', kernel: decode, entry: 'main' }] : [] },
});
const model = { causalAttention: false, slidingWindow: 257, layerTypes: ['sliding_attention', 'full_attention'], numLayers: 2 };
const [oneSided, twoSided] = ['attention_small.wgsl', 'attention_small_two_sided.wgsl'];
assertAttentionWindowShaders(model, path(twoSided));
assert.throws(() => assertAttentionWindowShaders(model, path(oneSided)), /"prefill_small" can cut/);
assert.throws(() => assertAttentionWindowShaders(model, path(twoSided, oneSided)), /"decode_small" can cut/);
assert.throws(() => assertAttentionWindowShaders({ ...model, layerTypes: null }, path(oneSided)), /"prefill_small" can cut/);
assert.throws(() => assertAttentionWindowShaders(model, null), /names no attention shader/);
for (const other of [{ causalAttention: true }, { slidingWindow: null }, { layerTypes: ['full_attention', 'full_attention'] }]) {
  assertAttentionWindowShaders({ ...model, ...other }, path(oneSided));
}

// Ten tokens at the end of 600: a causal model's cache is cut to the 266 rows they reach; this one's never is.
const tensor = { dtype: 'f32', buffer: {} };
const dispatch = (causalAttention, kvLayout = 'contiguous') => {
  const kv = { hasCache: true, kvLayout, kvLenForAttention: 600, totalSeqLen: 600, startPosForMask: 0, kvStart: 0, cachedK: {}, cachedV: {} };
  const params = buildAttentionDispatchParams({
    layerIdx: 0, numTokens: 10, isPrefill: true, numHeads: 3, numKVHeads: 1, headDim: 256, slidingWindow: 257,
    layerType: 'sliding_attention', layerTypes: model.layerTypes, queryPreAttnScalar: 256, causalAttention,
  }, { kvCache: { kvDtype: 'f32' } }, tensor, tensor, kv);
  return [params.effectiveSlidingWindow, params.causalForAttention, kv.kvLenForAttention, kv.kvStart];
};
assert.deepEqual(dispatch(false), [257, false, 600, 0]);
assert.deepEqual(dispatch(true), [257, true, 266, 334]);
assert.throws(() => dispatch(false, 'ring'), /needs a contiguous KV cache, not "ring"/);
console.log('attention-window-load.test: ok');
