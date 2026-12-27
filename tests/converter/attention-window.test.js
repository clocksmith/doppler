import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { applySourceAttentionWindow, resolveSourceAttentionWindow } from '../../src/converter/attention-window.js';

// EmbeddingGemma's source: 512 with attention in both directions is 257 counted each way.
const embeddingGemma = { model_type: 'gemma3_text', sliding_window: 512, use_bidirectional_attention: true };
const window = { causal: false, slidingWindow: 257, slidingWindowSides: 'both' };
assert.deepEqual(resolveSourceAttentionWindow(embeddingGemma), window);
assert.deepEqual(resolveSourceAttentionWindow({ model_type: 'gemma3', text_config: embeddingGemma }), window);
assert.equal(resolveSourceAttentionWindow({ ...embeddingGemma, sliding_window: 511 }).slidingWindow, 256);
assert.deepEqual(resolveSourceAttentionWindow({ ...embeddingGemma, sliding_window: null }),
  { causal: false, slidingWindow: null, slidingWindowSides: null });

// A causal source is left alone.
for (const causal of [undefined, null, false]) {
  assert.equal(resolveSourceAttentionWindow({ ...embeddingGemma, use_bidirectional_attention: causal }), null);
}
const causalAttention = { causal: true, slidingWindow: 512 };
assert.equal(applySourceAttentionWindow(causalAttention, { model_type: 'gemma3_text', sliding_window: 512 }, 'm'), causalAttention);

// The rule belongs to the family; another family's is not guessed.
assert.throws(() => resolveSourceAttentionWindow({ ...embeddingGemma, model_type: 'other' }), /"other".*does not know how/);

// Fields left out are filled in; other values are refused.
assert.deepEqual(applySourceAttentionWindow({ valueNorm: false }, embeddingGemma, 'm'), { valueNorm: false, ...window });
for (const wrong of [{ slidingWindow: null }, { slidingWindow: 512 }, { slidingWindowSides: 'past' }, { causal: true }]) {
  assert.throws(() => applySourceAttentionWindow(wrong, embeddingGemma, 'm'), /attends in both directions, gives/, JSON.stringify(wrong));
}

const { inference } = JSON.parse(readFileSync(new URL(
  '../../src/config/conversion/embeddinggemma/google-embeddinggemma-300m-q4k-ehf16-af32.json', import.meta.url), 'utf8'));
assert.deepEqual(applySourceAttentionWindow(inference.attention, embeddingGemma, 'm'), inference.attention);
console.log('attention-window.test: ok');
