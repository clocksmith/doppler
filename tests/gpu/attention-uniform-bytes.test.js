// Attention uniforms are encoded from the registry layout of the selected variant. This
// compares them with the fixed offsets the kernels were written against, for every variant
// that reaches each encoder. The recorder and device are fakes; no device is opened.
import assert from 'node:assert/strict';
import fs from 'node:fs';

globalThis.GPUBufferUsage ??= { COPY_SRC: 0x4, COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80 };
globalThis.GPUShaderStage ??= { COMPUTE: 0x2 };
// The executors accept only GPUBuffer instances.
globalThis.GPUBuffer ??= class GPUBuffer {};

const { setDevice } = await import('../../src/gpu/device.js');
const { createTensor } = await import('../../src/gpu/tensor.js');
const { destroyBufferPool } = await import('../../src/memory/buffer-pool.js');
const { KERNEL_CONFIGS } = await import('../../src/gpu/kernels/kernel-configs.js');
const { createUniformBufferWithView } = await import('../../src/gpu/kernels/uniform-utils.js');
const { executeFlashAttentionPrefill } = await import('../../src/gpu/kernels/attention/executors.js');
const { attentionSeqLenWord, createAttentionUniformBuffer } = await import('../../src/gpu/kernels/attention/executors-components.js');
const { recordAttention, recordAttentionBDPA } = await import('../../src/gpu/kernels/attention.js');
const { recordAttentionTiered } = await import('../../src/gpu/kernels/attention/tiered.js');
const { recordAttentionContiguousQuant } = await import('../../src/gpu/kernels/attention/contiguous-quantized.js');

// Fixed offsets, kept as the reference: [byte offset, 'u' | 'f', value].
const shared = (p) => [
  [0, 'u', p.numHeads], [4, 'u', p.numKVHeads], [8, 'u', p.headDim], [12, 'u', p.kvLen], [16, 'u', p.seqLen],
  [20, 'f', p.scale], [24, 'u', p.causal ? 1 : 0], [28, 'u', p.startPos], [32, 'f', p.attnSoftcap], [36, 'u', p.slidingWindow],
];
const paged = (p) => [
  [40, 'u', p.kvLenSource], [44, 'u', p.kvStart ?? 0], [48, 'u', p.pageSize ?? 0], [52, 'u', p.kvLayout ?? 0],
];
const REFERENCE = {
  attention: { label: 'attention_uniforms', size: 80, words: (p) => [...shared(p), ...paged(p),
    [56, 'u', p.bidirectionalSpanStart ?? 0], [60, 'u', p.bidirectionalSpanLength ?? 0]] },
  bdpa: { label: 'attention_bdpa_uniforms', size: 64, words: shared },
  flash: { label: 'attention_flash_uniforms', size: 64, words: (p) => [...shared(p), ...paged(p), [56, 'u', p.numKvSplits]] },
  reduce: { label: 'attention_flash_reduce_uniforms', size: 16, words: (p) => [
    [0, 'u', p.numHeads], [4, 'u', p.queryLen], [8, 'u', p.numKvSplits]] },
  tiered: { label: 'attention_tiered_uniforms', size: 80, words: (p) => [
    [0, 'u', p.numHeads], [4, 'u', p.numKVHeads], [8, 'u', p.headDim], [12, 'u', p.coldLen], [16, 'u', p.hotLen],
    [20, 'u', p.seqLen], [24, 'f', p.scale], [28, 'u', p.causal ? 1 : 0], [32, 'u', p.startPos],
    [36, 'f', p.attnSoftcap], [40, 'u', p.slidingWindow], [44, 'u', p.hotWindow], [48, 'u', p.hotStart],
    [52, 'u', p.coldPageSize], [56, 'u', p.coldLayout ?? 0], [60, 'u', p.hotLayout ?? 1]] },
  contiguousQuant: { label: 'attention_contiguous_quant_uniforms', size: 48, words: (p) => [...shared(p), [40, 'u', p.packedStride]] },
  contiguousQuantProd: { label: 'attention_contiguous_quant_uniforms', size: 64, words: (p) => [...shared(p),
    [40, 'u', p.packedStrideMSE], [44, 'u', p.packedStrideResidual]] },
};

function reference(kind, params) {
  const { label, size, words } = REFERENCE[kind];
  const view = new DataView(new ArrayBuffer(size));
  for (const [offset, type, value] of words(params)) {
    if (type === 'f') view.setFloat32(offset, value, true);
    else view.setUint32(offset, value, true);
  }
  return { label, bytes: [...new Uint8Array(view.buffer)] };
}

function capture(encode) {
  const captured = [];
  encode({ createUniformBuffer(data, label) { captured.push({ label, bytes: [...new Uint8Array(data)] }); return {}; } });
  assert.equal(captured.length, 1);
  return captured[0];
}

const BASE = {
  numHeads: 8, numKVHeads: 2, headDim: 256, kvLen: 4097, seqLen: 33, scale: 1 / Math.sqrt(256), causal: true, startPos: 4064,
  attnSoftcap: 50, slidingWindow: 512, kvLenSource: 1, kvStart: 7, pageSize: 128, kvLayout: 2,
  bidirectionalSpanStart: 0, bidirectionalSpanLength: 0, numKvSplits: 5, queryLen: 33,
};
// The disabled forms a model config can declare, and the largest encodable words.
const CASES = [
  BASE,
  { ...BASE, causal: false, attnSoftcap: 0, slidingWindow: 0, kvLenSource: 0, kvStart: 0, pageSize: 0, kvLayout: 0, seqLen: 1, kvLen: 1, startPos: 0 },
  { ...BASE, attnSoftcap: null, slidingWindow: null, kvStart: null, pageSize: null, kvLayout: null, bidirectionalSpanStart: null, bidirectionalSpanLength: null },
  { ...BASE, kvStart: undefined, pageSize: undefined, kvLayout: undefined, bidirectionalSpanStart: undefined, bidirectionalSpanLength: undefined },
  { ...BASE, kvLen: 0xFFFFFFFF, startPos: 0xFFFFFFFF, slidingWindow: 0xFFFFFFFF, scale: 1.1754944e-38, attnSoftcap: 3.4028234663852886e38 },
];

// The words executeAttention passes, in the registry's names.
function attentionValues(config, p) {
  return {
    num_heads: p.numHeads, num_kv_heads: p.numKVHeads, head_dim: p.headDim, kv_len: p.kvLen,
    seq_len: attentionSeqLenWord(config, p.seqLen, p.kvLen), query_len: p.seqLen, scale: p.scale,
    is_causal: p.causal ? 1 : 0, causal: p.causal ? 1 : 0, start_pos: p.startPos,
    attn_softcap: p.attnSoftcap ?? 0, sliding_window: p.slidingWindow ?? 0, kv_len_source: p.kvLenSource,
    kv_start: p.kvStart ?? 0, page_size: p.pageSize ?? 0, kv_layout: p.kvLayout ?? 0,
    bidirectional_span_start: p.bidirectionalSpanStart ?? 0, bidirectional_span_length: p.bidirectionalSpanLength ?? 0,
  };
}

// 1. Every layout that uses the shared encoder, over every declared form of the policy values.
const OWN_LAYOUT = new Set(['prefill_flash_head256_f16kv', 'prefill_flash_reduce', 'query_splitk_f32',
  'query_splitk_reduce_f32', 'paired', 'paired_tiled']);
let compared = 0;
for (const [variant, config] of Object.entries(KERNEL_CONFIGS.attention)) {
  if (OWN_LAYOUT.has(variant)) continue;
  const spans = config.uniforms.fields.some((field) => field.name === 'bidirectional_span_length');
  const cases = spans ? [...CASES, { ...BASE, bidirectionalSpanStart: 11, bidirectionalSpanLength: 23 }] : CASES;
  for (const params of cases) {
    assert.deepEqual(capture((recorder) => createAttentionUniformBuffer(null, recorder, config, attentionValues(config, params))),
      reference('attention', params), `attention/${variant}`);
    compared += 1;
  }
}
assert(compared >= 40 * CASES.length, `compared ${compared} encodings`);
for (const invalid of [{ seqLen: -1 }, { kvLen: 1.5 }, { scale: NaN }, { numKVHeads: undefined }]) {
  const config = KERNEL_CONFIGS.attention.decode;
  assert.throws(() => capture((recorder) => createAttentionUniformBuffer(
    null, recorder, config, attentionValues(config, { ...BASE, ...invalid }))), /requires/);
}

// 2. Each public entry, recorded on a fake device up to its bind group: the words the call site passes.
const STOP = new Error('uniform captured');
function fakeDevice(counts = {}, stopAt = null) {
  const pipeline = { getBindGroupLayout: () => ({}) };
  const count = (name) => { counts[name] = (counts[name] ?? 0) + 1; };
  return {
    features: new Set(['shader-f16', 'subgroups']),
    limits: {
      maxStorageBufferBindingSize: 1 << 24, maxBufferSize: 1 << 24, maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupStorageSize: 65536, maxStorageBuffersPerShaderStage: 16,
      maxUniformBufferBindingSize: 65536, maxComputeWorkgroupsPerDimension: 65535,
    },
    queue: { submit() {}, writeBuffer() { count('writeBuffer'); }, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer({ size, usage, label }) { count('createBuffer'); return Object.assign(new GPUBuffer(), { size, usage, label, destroy() {}, __dopplerFakeGPUBuffer: true }); },
    createBindGroup({ label }) { if (stopAt === null || label === stopAt) throw STOP; return {}; },
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createComputePipeline: () => pipeline,
    createComputePipelineAsync: async () => pipeline,
  };
}

async function captureAll(run, stopAt = null) {
  const device = fakeDevice({}, stopAt);
  const captured = [];
  destroyBufferPool();
  setDevice(device, { platformConfig: null, adapterInfo: { vendor: 'test', subgroupMinSize: 32, subgroupMaxSize: 32 } });
  let error = null;
  try {
    await run({
      device,
      createUniformBuffer(data, label) {
        captured.push({ label, bytes: [...new Uint8Array(data)] });
        return device.createBuffer({ size: data.byteLength, label });
      },
      beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
      trackTemporaryBuffer() {}, getEncoder: () => ({}),
    });
  } catch (thrown) {
    error = thrown;
  } finally {
    setDevice(null);
  }
  return { captured, error };
}

async function captureRecorded(run) {
  const { captured, error } = await captureAll(run);
  if (error !== STOP) throw error;
  assert.equal(captured.length, 1);
  return captured[0];
}

const buffer = (label) => Object.assign(new GPUBuffer(), { size: 1 << 22, label, usage: 0x80, destroy() {}, __dopplerFakeGPUBuffer: true });
const tensor = (dtype, label) => createTensor(buffer(label), dtype, [1, 8, 256], label);
const KV = { numKVHeads: 2, startPos: 60, seqLen: 2 };

// executeAttention, steered to each variant an execution path can pin.
const reached = new Set();
for (const [variant, config] of Object.entries(KERNEL_CONFIGS.attention)) {
  if (OWN_LAYOUT.has(variant) || variant === 'decode_gqa_splitk_combine') continue;
  const step = { op: 'attention', kernel: config.shaderFile, entry: config.entryPoint, constants: config.wgslOverrides };
  for (const decode of [true, false]) for (const headDim of [64, 128, 256, 512]) for (const [qType, kvType] of [['f32', 'f32'], ['f32', 'f16'], ['f16', 'f16']]) {
    for (const [policy, kvLayout] of [
      [{ attnSoftcap: 30, slidingWindow: 64, causal: true }, 'ring'], [{ attnSoftcap: null, slidingWindow: null, causal: false }, 'contiguous'],
      [{}, 'paged'], [{ attnSoftcap: 0, slidingWindow: 0, causal: true, startPos: 61 }, 'contiguous'],
    ]) {
      const seqLen = decode ? 1 : 3;
      const options = { seqLen, kvLen: 62, numKVHeads: variant.startsWith('decode_gqa') ? 1 : 2, scale: 0.0625, startPos: 59,
        kvStart: kvLayout === 'ring' ? 5 : 0, kvLayout, kvPageSize: kvLayout === 'paged' ? 32 : null, kvLenBuffer: decode ? buffer('len') : null,
        kvPageTable: kvLayout === 'paged' ? buffer('table') : null, layerIdx: 0, ...policy,
        kernelPath: { id: `${variant}-${decode}-${headDim}`, name: 'test', decode: { steps: [step] }, prefill: { steps: [step] } },
        outputGate: { dtype: 'f32', buffer: buffer('gate') } };
      const { captured, error } = await captureAll((recorder) => recordAttention(recorder, tensor(qType, 'Q'),
        tensor(kvType, 'K'), tensor(kvType, 'V'), null, 8, headDim, options));
      if (error !== STOP) { assert.equal(captured.length, 0, `${variant}: ${error}`); continue; }
      const expected = reference('attention', { numHeads: 8, headDim, attnSoftcap: 0, slidingWindow: 0, causal: true, ...options,
        kvLenSource: options.kvLenBuffer ? 1 : 0, pageSize: options.kvPageSize, kvLayout: { contiguous: 0, ring: 1, paged: 2 }[kvLayout] });
      assert.deepEqual(captured, [expected], `${variant} ${kvLayout}`);
      reached.add(variant);
    }
  }
}
// The shared encoder covers the rest above; they need device features or metadata this fake does not declare.
assert.deepEqual(Object.keys(KERNEL_CONFIGS.attention).filter((variant) => !reached.has(variant) && !OWN_LAYOUT.has(variant)),
  ['decode_lanes64_f16kv', 'decode_subgroup', 'decode_gqa_splitk', 'decode_gqa_splitk_combine', 'prefill_query_tile_f32', 'prefill_query_tile16_f32',
    'prefill_lanes64_f16kv', 'prefill_lanes128_f16kv', 'prefill_lanes256_f16kv', 'prefill_query_tile_f16kv', 'prefill_query_tile16_f16kv']);

// Targeted subgroup_id-capable capture preserves uniform byte coverage for decode_gqa_splitk & prefill_query_tile_f32.
{
  const originalNavigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: { gpu: { wgslLanguageFeatures: new Set(['subgroup_id']) } },
  });
  try {
    for (const [variant, extra] of [
      ['decode_gqa_splitk', { seqLen: 1, kvLen: 62, numKVHeads: 1, startPos: 61, kvLenBuffer: buffer('len') }],
      ['prefill_query_tile_f32', { seqLen: 3, kvLen: 62, numKVHeads: 2, startPos: 59, kvLenBuffer: null }],
    ]) {
      const config = KERNEL_CONFIGS.attention[variant];
      const step = { op: 'attention', kernel: config.shaderFile, entry: config.entryPoint, constants: config.wgslOverrides };
      const options = {
        scale: 0.0625, kvStart: 0, kvLayout: 'contiguous', kvPageSize: null, kvPageTable: null,
        attnSoftcap: 0, slidingWindow: 0, causal: true, layerIdx: 0, ...extra,
        kernelPath: { id: `${variant}-sgid`, name: 'test', decode: { steps: [step] }, prefill: { steps: [step] } },
      };
      const { captured, error } = await captureAll((recorder) => recordAttention(recorder, tensor('f32', 'Q'),
        tensor('f32', 'K'), tensor('f32', 'V'), null, 8, 256, options));
      if (error !== STOP) throw error;
      const expected = reference('attention', {
        numHeads: 8, headDim: 256, ...options, kvLenSource: options.kvLenBuffer ? 1 : 0, pageSize: 0, kvLayout: 0,
      });
      assert.deepEqual(captured, [expected], `${variant} with subgroup_id`);
    }
  } finally {
    if (originalNavigator) Object.defineProperty(globalThis, 'navigator', originalNavigator);
    else delete globalThis.navigator;
  }
}

const flash = { seqLen: 70, kvLen: 4000, numKVHeads: 2, scale: 0.0625, startPos: 3930, kvStart: 3, kvPageSize: null };
for (const policy of [{ attnSoftcap: 30, slidingWindow: 64, causal: true }, { attnSoftcap: null, slidingWindow: null, causal: false }]) {
  const { captured, error } = await captureAll((recorder) => executeFlashAttentionPrefill(recorder, tensor('f32', 'Q'),
    tensor('f16', 'K'), tensor('f16', 'V'), 8, 256, { ...flash, ...policy }), 'attention_flash_reduce_bg');
  if (error !== STOP) throw error;
  const words = { ...BASE, ...flash, ...policy, numHeads: 8, kvLenSource: 0, pageSize: 0, kvLayout: 0, numKvSplits: 8 };
  assert.deepEqual(captured, [reference('flash', words), reference('reduce', { ...words, queryLen: 70 })]);
}
for (const policy of [{ attnSoftcap: 30, slidingWindow: 64, causal: true }, { attnSoftcap: null, slidingWindow: null, causal: false }, {}]) {
  const options = { seqLen: 1, kvLen: 62, numKVHeads: 2, scale: 0.0625, startPos: 61, ropeCos: buffer('cos'), ropeSin: buffer('sin'), ...policy };
  assert.deepEqual(await captureRecorded((recorder) => recordAttentionBDPA(recorder, tensor('f16', 'Q'), tensor('f16', 'bk'),
    tensor('f16', 'bv'), buffer('pk'), buffer('pv'), buffer('index'), 8, 256, options)),
  reference('bdpa', { numHeads: 8, headDim: 256, attnSoftcap: 0, slidingWindow: 0, causal: true, ...options }));
}
for (const policy of [
  { attnSoftcap: 30, slidingWindow: 64, causal: true }, { attnSoftcap: null, slidingWindow: null, causal: false }, {},
]) {
  const defaults = { attnSoftcap: 0, slidingWindow: 0, causal: true, scale: 1 / Math.sqrt(256), numHeads: 8, headDim: 256 };
  for (const dtype of ['f16', 'f32']) {
    for (const extra of [{ hotWindow: 16, hotStart: 4, coldPageSize: 32, coldLayout: 2, hotLayout: 1 }, {}]) {
      const options = { ...KV, coldLen: 40, hotLen: 20, ...policy, ...extra };
      const expected = { ...defaults, hotWindow: 20, hotStart: 0, coldPageSize: 0, coldLayout: 2, hotLayout: 1, ...options };
      assert.deepEqual(await captureRecorded((recorder) => recordAttentionTiered(recorder, tensor(dtype, 'Q'),
        tensor('f16', 'hotK'), tensor('f16', 'hotV'), tensor('f16', 'coldK'), tensor('f16', 'coldV'), 8, 256,
        { ...options, coldPageTable: buffer('pages') })), reference('tiered', expected), `tiered ${dtype}`);
    }
  }
  for (const [mode, kind] of [['turboquant', 'contiguousQuant'], ['turboquant-prod', 'contiguousQuantProd']]) {
    const options = { ...KV, kvLen: 62, mode, packedStride: 64, packedStrideMSE: 48, packedStrideResidual: 12, ...policy };
    assert.deepEqual(await captureRecorded((recorder) => recordAttentionContiguousQuant(recorder, tensor('f32', 'Q'),
      buffer('k'), buffer('v'), buffer('sk'), buffer('sv'), 8, 256, { ...options,
        rotationMatrixBuffer: buffer('r'), codebookCentroidsBuffer: buffer('c'), residualKBuffer: buffer('rk'),
        residualVBuffer: buffer('rv'), residualNormsKBuffer: buffer('nk'), residualNormsVBuffer: buffer('nv'),
        qjlMatrixBuffer: buffer('q') })), reference(kind, { ...defaults, ...options }), mode);
  }
}

// 3. One encoding costs what the fixed-offset encoder cost: the same buffers and the same uploads.
function countEncoding(encode) {
  const counts = { ArrayBuffer: 0, DataView: 0 };
  const originals = { ArrayBuffer: globalThis.ArrayBuffer, DataView: globalThis.DataView };
  const device = fakeDevice(counts);
  for (const name of Object.keys(originals)) {
    globalThis[name] = new Proxy(originals[name], {
      construct(target, args, newTarget) { counts[name] += 1; return Reflect.construct(target, args, newTarget === globalThis[name] ? target : newTarget); },
    });
  }
  try {
    for (let i = 0; i < 100; i += 1) encode(device, { ...BASE, startPos: i });
  } finally {
    Object.assign(globalThis, originals);
  }
  return counts;
}
const decode = KERNEL_CONFIGS.attention.decode_online_f16kv;
const before = countEncoding((device, params) => createUniformBufferWithView('attention_uniforms', 80, (view) => {
  for (const [offset, type, value] of REFERENCE.attention.words(params)) {
    if (type === 'f') view.setFloat32(offset, value, true);
    else view.setUint32(offset, value, true);
  }
}, null, device));
const after = countEncoding((device, params) => createAttentionUniformBuffer(device, null, decode, attentionValues(decode, params)));
assert.deepEqual(after, before);
assert.deepEqual(after, { ArrayBuffer: 100, DataView: 100, createBuffer: 100, writeBuffer: 100 });

// No attention kernel keeps its own offsets.
const directory = new URL('../../src/gpu/kernels/attention/', import.meta.url);
assert.deepEqual(fs.readdirSync(directory).filter((file) => file.endsWith('.js')
  && /\.set(?:Uint|Int|Float)\d+\(/u.test(fs.readFileSync(new URL(file, directory), 'utf8'))), []);

console.log(`attention-uniform-bytes.test: ${compared} shared-encoder encodings plus every private encoder match, with equal allocations`);
