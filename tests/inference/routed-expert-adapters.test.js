import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';

const target = new URL('../../src/inference/pipelines/text/moe/routed-expert-chunks.js', import.meta.url).href;
const calls = [], released = [], buffers = [];
const buffer = (size, label = 'test') => {
  const value = { size, label, data: new Uint8Array(size) };
  buffers.push(value);
  return value;
};
const state = globalThis.routedAdapterTest = {
  buffer, released, fail: false, aborted: false, reads: 0,
  device: { queue: { submit() {}, writeBuffer(target, offset, data) {
    target.data.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), offset);
  }, async onSubmittedWorkDone() {} }, createCommandEncoder() {
    return { copyBufferToBuffer(source, from, destination, to, length) {
      destination.data.set(source.data.subarray(from, from + length), to);
    }, finish() { return {}; } };
  } },
  async read(source, start, size) { this.reads++; return source.data.slice(start, start + size).buffer; },
  async execute(recorder, options) {
    calls.push({ recorder, options });
    if (this.fail) throw Error('injected dispatch failure');
    const output = buffer(options.numTokens * options.hiddenSize * 4, 'result');
    output.data.set(options.inputTensor.buffer.data.subarray(0, output.size));
    return { buffer: output };
  },
  async remap(indices, map, count, sourceCount, slots, recorder) {
    calls.push({ remap: { indices, map, count, sourceCount, slots, recorder } });
    const result = buffer(count * 4, 'remapped');
    const sourceIds = new Uint32Array(indices.data.buffer, 0, count), mapping = new Uint32Array(map.data.buffer);
    new Uint32Array(result.data.buffer).set(Array.from(sourceIds, id => mapping[id]));
    return result;
  },
  async scatter(input, weights, { numTokens, hiddenSize, topK, outputBuffer }) {
    const out = outputBuffer ?? buffer(numTokens * hiddenSize * 4, 'scattered');
    const src = new Float32Array(input.buffer.data.buffer);
    const w = new Float32Array(weights.data.buffer);
    const dst = new Float32Array(out.data.buffer);
    for (let t = 0; t < numTokens; t++) {
      for (let c = 0; c < hiddenSize; c++) {
        let sum = 0;
        for (let k = 0; k < topK; k++) sum += w[t * topK + k] * src[(t * topK + k) * hiddenSize + c];
        dst[t * hiddenSize + c] = sum;
      }
    }
    return { buffer: out };
  },
};
const modules = {
  '../../../../config/runtime.js': 'export const getRuntimeConfig=()=>({shared:{debug:{profiler:{enabled:false}}}});',
  '../../../../memory/buffer-pool.js': `export const acquireBuffer=(n,_u,l)=>routedAdapterTest.buffer(n,l);
    export const releaseBuffer=b=>routedAdapterTest.released.push(b);
    export const readBufferSlice=(...a)=>routedAdapterTest.read(...a);`,
  '../../../../gpu/device.js': 'export const getDevice=()=>routedAdapterTest.device;',
  '../../../../gpu/tensor.js': 'export const createTensor=(buffer,dtype,shape)=>({buffer,dtype,shape});',
  '../../../../gpu/kernels/moe-route.js': `export const runRouteRemap=(...a)=>routedAdapterTest.remap(...a);
    export const runRouteScatter=(...a)=>routedAdapterTest.scatter(...a);`,
  './qwen-route-executor.js': `export const runQwenRouteExperts=o=>routedAdapterTest.execute(null,o);
    export const recordQwenRouteExperts=(r,o)=>routedAdapterTest.execute(r,o);`,
};
const hooks = registerHooks({ resolve(specifier, context, next) {
  if (context.parentURL === target && modules[specifier]) return { url: `data:text/javascript,${encodeURIComponent(modules[specifier])}`, shortCircuit: true };
  return next(specifier, context);
} });
try {
  const { executeRoutedExpertChunks: execute } = await import(target);
  const input = buffer(3 * 2 * 4, 'input');
  input.data.set(Uint8Array.from({ length: input.size }, (_, i) => i + 1));
  const indices = buffer(3 * 4, 'indices');
  new Uint32Array(indices.data.buffer).set([3, 1, 2]);
  const weightsBuffer = buffer(3 * 4, 'routes');
  const weights = { numExperts: 4 };
  const prepared = [];
  const loader = { async prepareRoutedExperts(layer, ids, signal, phase) {
    prepared.push({ layer, ids, phase }); return weights;
  } };
  const options = { inputTensor: { buffer: input }, indicesBuffer: indices, weightsBuffer,
    numTokens: 3, topK: 1, hiddenSize: 2, layerIdx: 0, phase: 'prefill',
    activationDtype: 'f32', groupedPrefill: true, kernelPath: {} };
  const policy = { routeChunkTokens: 2, storageMode: 'compact-decode' };
  const output = await execute(options, loader, policy);
  assert.deepEqual(output.buffer.data, input.data);
  assert.deepEqual(prepared.map(row => row.ids), [[3, 1], [2]]);
  assert.deepEqual(calls.map(row => row.options.numTokens), [2, 1]);
  assert(calls.every(row => row.options.groupedPrefill && row.options.kernelPath === options.kernelPath));
  assert(!released.includes(input) && !released.includes(indices) && !released.includes(weightsBuffer));
  calls.length = 0;
  weights.sourceExpertToSlot = buffer(16, 'map'); weights.sourceNumExperts = 4; weights.numExperts = 2;
  const sharedSlot = { weights: { layerOwned: true }, residual: null, gate: { layerOwned: true } };
  const recorder = { submitPartial() {}, trackTemporaryBuffer(value) { released.push(value); } };
  await execute({ ...options, numTokens: 1, phase: 'decode', groupedPrefill: false, sharedSlot }, loader, policy, undefined, recorder);
  assert.equal(calls[0].remap.sourceCount, 4);
  assert.equal(calls[1].options.sharedSlot, sharedSlot);
  assert.equal(calls[1].recorder, recorder);
  assert.equal(calls[1].options.indicesBuffer.label, 'remapped');
  assert(!released.includes(sharedSlot.weights) && !released.includes(weights.sourceExpertToSlot));
  for (const unsupported of [
    { ...options, sharedSlot },
    { ...options, groupedPrefill: true, phase: 'decode', numTokens: 1 },
    { ...options, groupedPrefill: false, phase: 'decode', numTokens: 1, sharedSlot: { residual: {} } },
  ]) await assert.rejects(execute(unsupported, loader, policy), /Grouped routed experts|Paged shared slots/);
  delete weights.sourceExpertToSlot; delete weights.sourceNumExperts;
  const tieredPolicy = { routeChunkTokens: 256, storageMode: 'tiered-compact' };
  const residentWeights = { numExperts: 4 };
  const residentLoader = { getResidentRoutedExpertWeights: () => residentWeights,
    getRoutedExpertCapacity: () => 2, prepareRoutedExperts: async () => { throw Error('resident must bypass preparation'); } };
  const readsBefore = state.reads;
  calls.length = 0;
  await execute(options, residentLoader, tieredPolicy);
  assert.equal(state.reads, readsBefore, 'complete resident bank bypasses route readback');
  assert.equal(calls.length, 1);
  assert.equal(calls[0].options.indicesBuffer, indices, 'resident execution uses original GPU source IDs');
  assert.equal(calls[0].options.numTokens, 3);
  const tieredInput = buffer(5 * 2 * 4, 'tiered input');
  new Float32Array(tieredInput.data.buffer).set([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
  const tieredIndices = buffer(5 * 4, 'tiered indices');
  new Uint32Array(tieredIndices.data.buffer).set([3, 1, 2, 0, 3]);
  const tieredRouteWeights = buffer(5 * 4, 'tiered route weights');
  new Float32Array(tieredRouteWeights.data.buffer).fill(1.0);
  const map = buffer(4 * 4, 'tiered source map');
  const tieredPrepared = [];
  const streamed = { getResidentRoutedExpertWeights: () => null, getRoutedExpertCapacity: () => 2,
    prepareRoutedExperts: async (layer, ids, signal, phase) => {
      tieredPrepared.push({ layer, ids: [...ids], phase });
      const slots = new Uint32Array(map.data.buffer); slots.fill(0xffffffff);
      ids.forEach((id, slot) => { slots[id] = slot; });
      return { numExperts: 2, sourceNumExperts: 4, sourceExpertToSlot: map };
    } };
  const tieredOptions = { ...options, numTokens: 5, inputTensor: { buffer: tieredInput }, indicesBuffer: tieredIndices,
    weightsBuffer: tieredRouteWeights };
  calls.length = 0;
  const tieredOutput = await execute(tieredOptions, streamed, tieredPolicy);
  assert.deepEqual(tieredOutput.buffer.data, tieredInput.data);
  // Disjoint expert waves: [3, 1] covers tokens [0, 1, 4] and [2, 0] covers [2, 3] — expert 3 loaded ONCE, not twice!
  assert.deepEqual(tieredPrepared.map(row => row.ids), [[3, 1], [2, 0]]);
  assert.ok(tieredPrepared.every(row => row.phase === 'prefill'));
  const chunks = calls.filter(row => row.options);
  assert.deepEqual(chunks.map(row => row.options.numTokens), [3, 2], 'expert-grouped waves dispatch only active routes per disjoint expert wave');
  assert.deepEqual(chunks.map(row => [...new Uint32Array(row.options.indicesBuffer.data.buffer)]), [[0, 1, 0], [0, 1]],
    'every wave receives compact slot IDs, never original source IDs');
  assert.ok(chunks.every(row => released.includes(row.options.indicesBuffer)), 'temporary remaps follow chunk ownership');
  await assert.rejects(execute(tieredOptions, { ...streamed, getRoutedExpertCapacity: undefined }, tieredPolicy), /explicit admitted capacity/);
  calls.length = 0;
  state.fail = true;
  const allocationStart = buffers.length;
  await assert.rejects(execute(options, loader, policy), /injected dispatch failure/);
  assert(buffers.slice(allocationStart).every(value => released.includes(value)), 'Failed chunk and output allocations settle');
  const tieredFailureStart = buffers.length;
  await assert.rejects(execute(tieredOptions, streamed, tieredPolicy), /injected dispatch failure/);
  assert.ok(buffers.slice(tieredFailureStart).every(value => released.includes(value)), 'failed tiered chunk retains no copied inputs/remap/output');
  assert.ok(!released.includes(map), 'loader owns the stable source-to-slot map');
  const aborted = new AbortController(); aborted.abort();
  const count = prepared.length;
  await assert.rejects(execute(options, loader, policy, aborted.signal), /abort/i);
  assert.equal(prepared.length, count);

  // Single readback per routeChunkTokens + expert-grouped disjoint waves (each unique expert loaded once per window)
  {
    state.fail = false;
    const sharedInput = buffer(6 * 2 * 4, 'shared input');
    new Float32Array(sharedInput.data.buffer).set([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    // 6 tokens, topK=2, capacity=4, 6 unique experts {0,1,2,3,4,5} scattered across non-adjacent tokens.
    // Contiguous packing took 3 subchunks loading 10 experts; disjoint waves take 2 waves loading 6 experts (1.0x).
    const sharedIndices = buffer(6 * 2 * 4, 'shared indices');
    new Uint32Array(sharedIndices.data.buffer).set([
      0, 1,
      2, 3,
      4, 5,
      0, 4,
      1, 5,
      2, 3,
    ]);
    const sharedWeights = buffer(6 * 2 * 4, 'shared route weights');
    new Float32Array(sharedWeights.data.buffer).fill(0.5); // 2 routes * 0.5 == 1.0 -> scatter sum reproduces exact input
    const sharedMap = buffer(8 * 4, 'shared source map');
    const sharedPrepared = [];
    const sharedLoader = {
      getResidentRoutedExpertWeights: () => null,
      getRoutedExpertCapacity: () => 4,
      prepareRoutedExperts: async (layer, ids, signal, phase) => {
        signal?.throwIfAborted();
        sharedPrepared.push({ layer, ids: [...ids], phase });
        const slots = new Uint32Array(sharedMap.data.buffer);
        slots.fill(0xffffffff);
        ids.forEach((id, slot) => { slots[id] = slot; });
        return { numExperts: 4, sourceNumExperts: 8, sourceExpertToSlot: sharedMap };
      },
    };
    const readsBeforeShared = state.reads;
    calls.length = 0;
    const sharedOut = await execute({
      ...options,
      numTokens: 6,
      topK: 2,
      inputTensor: { buffer: sharedInput },
      indicesBuffer: sharedIndices,
      weightsBuffer: sharedWeights,
    }, sharedLoader, tieredPolicy);
    assert.deepEqual(sharedOut.buffer.data, sharedInput.data, 'expert-grouped wave execution preserves exact per-token output');
    assert.equal(state.reads - readsBeforeShared, 1, 'single CPU route readback per routeChunkTokens window');
    assert.deepEqual(sharedPrepared.map(row => row.ids), [[0, 1, 2, 3], [4, 5]], 'each unique expert is prepared once across 2 disjoint waves');
    const sharedChunks = calls.filter(row => row.options);
    // Wave 0 ({0,1,2,3}) covers 8 routes; Wave 1 ({4,5}) covers 4 routes; total = 12 = 6*2 (zero wasted FLOPs).
    assert.deepEqual(sharedChunks.map(row => row.options.numTokens), [8, 4]);
    assert.ok(sharedChunks.every(row => row.options.topK === 1));

    // Single-wave zero-copy fast path when all tokens (> floor(capacity/topK)) fit within capacity unique experts:
    // zero chunk/wave copy buffers allocated and single readback.
    const fastInput = buffer(4 * 2 * 4, 'fast input');
    new Float32Array(fastInput.data.buffer).set([11, 12, 13, 14, 15, 16, 17, 18]);
    const fastIndices = buffer(4 * 2 * 4, 'fast indices');
    new Uint32Array(fastIndices.data.buffer).set([0, 1, 1, 2, 2, 3, 0, 3]);
    const fastWeights = buffer(4 * 2 * 4, 'fast route weights');
    new Float32Array(fastWeights.data.buffer).fill(0.5);
    const readsBeforeFast = state.reads;
    const allocBeforeFast = buffers.length;
    calls.length = 0;
    const fastOut = await execute({
      ...options,
      numTokens: 4,
      topK: 2,
      inputTensor: { buffer: fastInput },
      indicesBuffer: fastIndices,
      weightsBuffer: fastWeights,
    }, sharedLoader, tieredPolicy);
    assert.deepEqual(fastOut.buffer.data, fastInput.data);
    assert.equal(state.reads - readsBeforeFast, 1);
    assert.equal(calls.filter(row => row.options).length, 1);
    assert.equal(calls.filter(row => row.options)[0].options.numTokens, 4);
    assert.ok(!buffers.slice(allocBeforeFast).some(b => b.label === 'routed_prefill_output' || b.label === 'routed_wave_down_all'),
      'single wave takes zero-copy fast path');

    // Multi-routeChunkTokens pipelining: routeChunkTokens=4 over 6 tokens uses 2 readbacks and preserves exact output.
    const readsBeforePipe = state.reads;
    calls.length = 0;
    const pipeOut = await execute({
      ...options,
      numTokens: 6,
      topK: 2,
      inputTensor: { buffer: sharedInput },
      indicesBuffer: sharedIndices,
      weightsBuffer: sharedWeights,
    }, sharedLoader, { routeChunkTokens: 4, storageMode: 'tiered-compact' });
    assert.deepEqual(pipeOut.buffer.data, sharedInput.data);
    assert.equal(state.reads - readsBeforePipe, 2, 'one readback per routeChunkTokens window');

    // Clean abort between expert waves releases all temporary wave, window, and output buffers without leak.
    const midAbort = new AbortController();
    let prepCount = 0;
    const abortStart = buffers.length;
    await assert.rejects(execute({
      ...options,
      numTokens: 6,
      topK: 2,
      inputTensor: { buffer: sharedInput },
      indicesBuffer: sharedIndices,
      weightsBuffer: sharedWeights,
    }, {
      ...sharedLoader,
      prepareRoutedExperts: async (layer, ids, signal, phase) => {
        if (++prepCount === 2) midAbort.abort();
        return sharedLoader.prepareRoutedExperts(layer, ids, signal, phase);
      },
    }, tieredPolicy, midAbort.signal), /abort/i);
    assert.ok(buffers.slice(abortStart).every(value => released.includes(value)), 'mid-wave abort releases all temporary buffers');
  }

  console.log('routed grouped prefill and non-residual shared-slot decode adapters passed (CPU contract doubles)');
} finally { hooks.deregister(); delete globalThis.routedAdapterTest; }
