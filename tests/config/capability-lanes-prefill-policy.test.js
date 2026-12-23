// Which models and GPUs get the faster prefill kernels, and what the transforms change.
import assert from 'node:assert/strict';
import { resolveCapabilityTransforms } from '../../src/rules/capability-transform-resolver.js';
import { useF16ProductPrefillProjections, useLanesPrefillAttention } from '../../src/config/transforms/execution-graph-transforms.js';
import { packTokenSequences } from '../../src/inference/pipelines/text/embedding/embedding-batch.js';

const select = (modelId, adapterInfo, capabilities = {}, graph = {}) => resolveCapabilityTransforms(
  { hasSubgroups: true, hasF16: true, maxWorkgroupStorageSize: 32768, adapterInfo, ...capabilities },
  { id: 'any', vendor: adapterInfo?.vendor ?? 'any', architecture: 'any' },
  { activationDtype: 'f32', kvDtype: 'f16', modelId, ...graph },
).names;
const fixed32 = { vendor: 'any', subgroupMinSize: 32, subgroupMaxSize: 32 };
const embedding = 'qwen-3-embedding-0-6b-q4k-ehf16-af32', text = 'qwen-3-5-0-8b-q4k-ehaf16';
const kernels = ['useLanesPrefillAttention', 'useF16ProductPrefillProjections'];

assert.deepEqual(select(embedding, fixed32), kernels);
assert.deepEqual(select(text, fixed32), [...kernels, 'useSubgroupLinearAttentionPrefill']);
// The kernels need exactly 32 lanes: a range, another size or an unknown size keeps the manifest graph.
for (const adapterInfo of [{ vendor: 'any', subgroupMinSize: 16, subgroupMaxSize: 32 }, { vendor: 'any', subgroupMinSize: 64, subgroupMaxSize: 64 }, { vendor: 'any' }]) {
  for (const model of [embedding, text]) {
    const names = select(model, adapterInfo);
    assert(!names.some((name) => kernels.includes(name)), `${model} ${JSON.stringify(adapterInfo)} selected ${names}`);
  }
}
assert(!select('another-model', fixed32).some((name) => kernels.includes(name)));
assert(!select(embedding, fixed32, { hasF16: false }).some((name) => kernels.includes(name)));

const graph = {
  kernels: {
    attention: { kernel: 'attention_head128_f16kv.wgsl', entry: 'main', digest: `sha256:${'0'.repeat(64)}` },
    projection: { kernel: 'fused_matmul_q4_widetile.wgsl', entry: 'main', digest: `sha256:${'0'.repeat(64)}`, constants: { TILE_M: 4 } },
    other: { kernel: 'rmsnorm.wgsl', entry: 'main', digest: `sha256:${'0'.repeat(64)}` },
  },
  preLayer: [], postLayer: [],
  prefill: [['q_proj', 'projection', 'q'], ['attention', 'attention'], ['input_norm', 'other'], { layers: [0], steps: [['q_proj', 'projection', 'q']] }],
  decode: [['q_proj', 'projection', 'q'], ['attention', 'attention']],
};
const before = structuredClone(graph);
const lanes = useLanesPrefillAttention(graph, { headDim: 128 });
const attention = lanes.kernels[lanes.prefill[1][1]];
assert.equal(attention.kernel, 'attention_prefill_lanes_f16kv.wgsl');
assert.deepEqual(attention.constants, { HEAD_DIM: 128 });
assert.notEqual(attention.digest, graph.kernels.attention.digest);
const products = useF16ProductPrefillProjections(graph, {});
assert.equal(products.kernels[products.prefill[0][1]].kernel, 'fused_matmul_q4_widetile_f16_products.wgsl');
assert.equal(products.prefill[3].steps[0][1], products.prefill[0][1], 'layer groups follow the same replacement');
for (const changed of [lanes, products]) {
  assert.deepEqual(changed.decode, before.decode, 'decode keeps its kernels');
  assert.equal(changed.prefill[2][1], 'other');
}
assert.deepEqual(graph, before, 'the source graph is not modified');
assert.equal(useLanesPrefillAttention(graph, { headDim: 64 }), null, 'unsupported head widths keep the manifest kernel');

// Packing keeps order, never splits a text, and gives an over-long text its own prefill.
const lengths = [3, 4, 2, 11, 1, 6, 3];
const sequences = lengths.map((length, id) => Array(length).fill(id));
const groups = packTokenSequences(sequences, 9);
assert.deepEqual(groups.map((group) => group.map((tokens) => tokens.length)), [[3, 4, 2], [11], [1, 6], [3]]);
assert.deepEqual(groups.flat(), sequences);
assert.deepEqual(packTokenSequences([], 9), []);
console.log('capability-lanes-prefill-policy.test: passed');
