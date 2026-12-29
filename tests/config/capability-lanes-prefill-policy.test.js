// Which models and GPUs get the faster prefill kernels, and what the transforms change.
import assert from 'node:assert/strict';
import { resolveCapabilityTransforms } from '../../src/rules/capability-transform-resolver.js';
import { useF16ProductDecodeProjections, useF16ProductPrefillProjections, useLanesDecodeAttention, useLanesPrefillAttention } from '../../src/config/transforms/execution-graph-transforms.js';
import { packTokenSequences } from '../../src/inference/pipelines/text/embedding/embedding-batch.js';

const select = (modelId, adapterInfo, capabilities = {}, graph = {}) => resolveCapabilityTransforms(
  { hasSubgroups: true, hasF16: true, maxWorkgroupStorageSize: 32768, wgslLanguageFeatures: ['subgroup_id'], adapterInfo, ...capabilities },
  { id: 'any', vendor: adapterInfo?.vendor ?? 'any', architecture: 'any' },
  { activationDtype: 'f32', kvDtype: 'f16', modelId, ...graph },
).names;
const fixed32 = { vendor: 'any', subgroupMinSize: 32, subgroupMaxSize: 32 };
const rdna3 = { vendor: 'amd', subgroupMinSize: 32, subgroupMaxSize: 64 };
const fixed64 = { vendor: 'any', subgroupMinSize: 64, subgroupMaxSize: 64 };
const embedding = 'qwen-3-embedding-0-6b-q4k-ehf16-af32', text = 'qwen-3-5-0-8b-q4k-ehaf16', narrowHeads = 'lfm2-5-1-2b-instruct-q4k-ehf16-af32';
const kernels = ['useLanesPrefillAttention', 'useF16ProductPrefillProjections'];

for (const adapterInfo of [fixed32, rdna3, fixed64]) {
  assert.deepEqual(select(embedding, adapterInfo), kernels);
  assert.deepEqual(select(text, adapterInfo), [...kernels, 'useF16ProductDecodeProjections']);
  assert.deepEqual(select(narrowHeads, adapterInfo), ['useLanesPrefillAttention', 'useLanesDecodeAttention']);
}
// The kernels need 32-lane subgroup partitions: narrower ranges (8..32, 16..32) or unknown size keep the manifest graph.
for (const adapterInfo of [{ vendor: 'intel', subgroupMinSize: 8, subgroupMaxSize: 32 }, { vendor: 'any', subgroupMinSize: 16, subgroupMaxSize: 32 }, { vendor: 'any' }]) {
  for (const model of [embedding, text, narrowHeads]) {
    const names = select(model, adapterInfo);
    assert(!names.some((name) => [...kernels, 'useLanesDecodeAttention'].includes(name)), `${model} ${JSON.stringify(adapterInfo)} selected ${names}`);
  }
}
assert(!select('another-model', fixed32).some((name) => kernels.includes(name)));
assert(!select(embedding, fixed32, { hasF16: false }).some((name) => kernels.includes(name)));
assert(!select(embedding, rdna3, { hasSubgroups: false }).some((name) => kernels.includes(name)));
// They address lanes by subgroup number, a WGSL language feature of its own.
for (const adapterInfo of [fixed32, rdna3]) for (const model of [embedding, text, narrowHeads]) for (const wgslLanguageFeatures of [[], undefined]) {
  assert(!select(model, adapterInfo, { wgslLanguageFeatures }).some((name) => [...kernels, 'useLanesDecodeAttention'].includes(name)), `${model} without subgroup_id`);
}

const graph = {
  kernels: {
    attention: { kernel: 'attention_head128_f16kv.wgsl', entry: 'main', digest: `sha256:${'0'.repeat(64)}` },
    projection: { kernel: 'fused_matmul_q4_widetile.wgsl', entry: 'main', digest: `sha256:${'0'.repeat(64)}`, constants: { TILE_M: 4 } },
    vector: { kernel: 'fused_matmul_q4.wgsl', entry: 'main_gemv', digest: `sha256:${'0'.repeat(64)}`, constants: { COLS_PER_WG: 64, THREADS_PER_COL_GEMV: 4 } },
    other: { kernel: 'rmsnorm.wgsl', entry: 'main', digest: `sha256:${'0'.repeat(64)}` },
  },
  preLayer: [], postLayer: [['lm_head', 'vector', 'lm_head'], ['lm_head_prefill', 'projection', 'lm_head']],
  prefill: [['q_proj', 'projection', 'q'], ['attention', 'attention'], ['input_norm', 'other'], { layers: [0], steps: [['q_proj', 'projection', 'q']] }],
  decode: [['q_proj', 'projection', 'q'], ['attention', 'attention'], ['o_proj', 'vector', 'o']],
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
const vector = useF16ProductDecodeProjections(graph, {});
for (const step of [vector.decode[2], vector.postLayer[0]]) {
  const entry = vector.kernels[step[1]];
  assert.equal(entry.kernel, 'fused_matmul_q4_gemv_f16_products.wgsl');
  assert.equal(entry.constants, undefined, 'the old kernel\'s column split does not carry over');
}
assert.deepEqual([vector.prefill, vector.decode.slice(0, 2), vector.postLayer[1]], [before.prefill, before.decode.slice(0, 2), before.postLayer[1]]);
assert.equal(useF16ProductDecodeProjections({ ...graph, decode: [], postLayer: [] }, {}), null);
assert.deepEqual(graph, before, 'the source graph is not modified');
const narrow = useLanesPrefillAttention(graph, { headDim: 64 });
assert.equal(narrow.kernels[narrow.prefill[1][1]].kernel, 'attention_prefill_lanes_head64_f16kv.wgsl');
assert.deepEqual(narrow.kernels[narrow.prefill[1][1]].constants, { HEAD_DIM: 64 });
assert.equal(useLanesPrefillAttention(graph, { headDim: 96 }), null, 'unsupported head widths keep the manifest kernel');
const online = { ...graph, kernels: { ...graph.kernels, attention: { ...graph.kernels.attention, kernel: 'attention_decode_online_f16kv.wgsl' } } };
const split = useLanesDecodeAttention(online, { headDim: 64 });
assert.equal(split.kernels[split.decode[1][1]].kernel, 'attention_decode_lanes_f16kv.wgsl');
assert.deepEqual(split.prefill, online.prefill, 'prefill keeps its kernels');
assert.equal(useLanesDecodeAttention(online, { headDim: 128 }), null);
assert.equal(useLanesDecodeAttention(graph, { headDim: 64 }), null, 'only the online decode kernel is replaced');

// Packing keeps order, never splits a text, and gives an over-long text its own prefill.
const lengths = [3, 4, 2, 11, 1, 6, 3];
const sequences = lengths.map((length, id) => Array(length).fill(id));
const groups = packTokenSequences(sequences, 9);
assert.deepEqual(groups.map((group) => group.map((tokens) => tokens.length)), [[3, 4, 2], [11], [1, 6], [3]]);
assert.deepEqual(groups.flat(), sequences);
assert.deepEqual(packTokenSequences([], 9), []);
console.log('capability-lanes-prefill-policy.test: passed');
