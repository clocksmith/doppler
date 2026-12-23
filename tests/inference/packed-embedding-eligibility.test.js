// Several texts share one embedding prefill only when each would get the result it gets alone.
import assert from 'node:assert/strict';
import { embedPack, planEmbeddingPacks } from '../../src/inference/pipelines/text/operations/execution.js';
import { prefillPackedEmbeddings, resolvePackedEmbeddingTokens } from '../../src/inference/pipelines/text/generator/adapters/training.js';

const attention = (kernel, constants) => [{ op: 'attention', kernel, entry: 'main', ...(constants ? { constants } : {}) }];
const lanes = attention('attention_prefill_lanes_f16kv.wgsl', { HEAD_DIM: 128 });
const path = (steps) => ({ id: 'test', name: 'test', activationDtype: 'f32', layerPhases: { prefill: { steps }, decode: { steps } }, prefill: { steps }, decode: { steps } });
const state = (config = {}, rest = {}) => ({
  modelConfig: { numLayers: 2, slidingWindow: null, layerTypes: ['full_attention', 'full_attention'], ...config },
  useGPU: true, kvCache: { layout: 'contiguous', maxSeqLen: 2048 }, convLayerStates: new Map(),
  runtimeConfig: { inference: { session: {} }, shared: { debug: { probes: [] } } }, ...rest,
});
const options = (extra = {}) => ({ embeddingMode: 'last', debug: false, executionPlan: { kernelPath: path(lanes) }, ...extra });

assert.equal(resolvePackedEmbeddingTokens(state(), options()), 512);
assert.equal(resolvePackedEmbeddingTokens(state({}, { kvCache: { layout: 'contiguous', maxSeqLen: 128 } }), options()), 128);
for (const [label, value, opts] of [
  ['mean pooling', state(), options({ embeddingMode: 'mean' })],
  ['sliding window', state({ slidingWindow: 512 }), options()],
  ['recurrent layer', state({ layerTypes: ['full_attention', 'linear_attention'] }), options()],
  ['bidirectional attention', state({ causalAttention: false }), options()],
  ['ring cache', state({}, { kvCache: { layout: 'ring', maxSeqLen: 2048 } }), options()],
  ['convolution state', state({}, { convLayerStates: new Map([[0, {}]]) }), options()],
  ['cache writes off', state({}, { runtimeConfig: { inference: { session: { skipEmbeddingKVCacheWrites: true } } } }), options()],
  ['sectioned positions', state({ mropeSection: [24, 20, 20] }), options()],
  ['no GPU', state({}, { useGPU: false }), options()],
  ['debug run', state(), options({ debug: true })],
  ['probes', state({}, { runtimeConfig: { inference: { session: {} }, shared: { debug: { probes: [{}] } } } }), options()],
  ['attention kernel without sequence boundaries', state(), options({ executionPlan: { kernelPath: path(attention('attention_head128_f16kv.wgsl')) } })],
  ['no kernel path', state(), options({ executionPlan: null })],
]) assert.equal(resolvePackedEmbeddingTokens(value, opts), 0, label);

// A text with no tokens has no last token to read, and a lone text gains nothing from packing.
const alone = [];
const pipeline = {
  ...state(), executionPlanState: { activePlanId: 'primary', primaryPlan: { id: 'primary' } }, planEmbeddingPacks, embedPack, resetForBatch() {}, async embed(prompt) { alone.push(prompt); return { prompt }; },
  runtimeConfig: { inference: { session: {}, generation: { embeddingMode: 'last' }, chatTemplate: { enabled: false } }, shared: { debug: { probes: [] } } },
  generator: {
    packedEmbeddingTokenBudget: () => 4,
    _resolvePromptOrInputIds: (prompt) => Array.from(prompt),
    async prefillPackedEmbeddings(sequences) { return sequences.map((tokens) => ({ packed: tokens.join('') })); },
  },
};
for (const prompts of [['', 'ab'], ['ab', '']]) assert.equal(await pipeline.planEmbeddingPacks(prompts), null);
const packs = await pipeline.planEmbeddingPacks(['ab', 'cd', 'longer', 'e']);
assert.deepEqual(packs.map((pack) => pack.prompts), [['ab', 'cd'], ['longer'], ['e']]);
const embedded = [];
for (const pack of packs) embedded.push(...await pipeline.embedPack(pack));
assert.deepEqual(embedded, [{ packed: 'ab' }, { packed: 'cd' }, { prompt: 'longer' }, { prompt: 'e' }]);
assert.deepEqual(alone, ['longer', 'e']);
await assert.rejects(prefillPackedEmbeddings.call({ _state: { isLoaded: true } }, [[], [1]]), /at least one token/);
console.log('packed-embedding-eligibility.test: passed');
