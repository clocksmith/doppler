// The pool must hand the kernels the same expert bytes a fully loaded bank holds, whatever was evicted before.
// A mock device keeps every buffer in memory; no GPU is opened.
import assert from 'node:assert/strict';

globalThis.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
const { setDevice } = await import('../../src/gpu/device.js');
const { createLayerClock, Inkling2ExpertPool, planInkling2ExpertPool, readTensorRange } = await import('../../src/loader/experts/inkling2-expert-pool.js');
const { DEFAULT_EXPERT_CACHE_CONFIG, validateInkling2PoolConfig } = await import('../../src/config/schema/runtime/loading.schema.js');

globalThis.GPUMapMode ??= { READ: 1, WRITE: 2 };

const contents = new Map();
const device = {
  features: new Set(), limits: { maxStorageBufferBindingSize: 1 << 28, maxBufferSize: 1 << 28 },
  queue: {
    submit(commands) { for (const copies of commands) for (const [source, from, target, to, size] of copies) { assert.ok(!source.mapped, 'an upload is unmapped before it is submitted'); contents.get(target).set(contents.get(source).subarray(from, from + size), to); } },
    onSubmittedWorkDone: () => Promise.resolve(),
    writeBuffer(buffer, offset, data, dataOffset = 0, size = undefined) {
      const bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data, dataOffset, size);
      contents.get(buffer).set(bytes, offset);
    },
  },
  createBindGroup: () => ({}),
  createCommandEncoder() { const copies = []; return { copyBufferToBuffer: (...copy) => { copies.push(copy); }, finish: () => copies }; },
  createBuffer({ size, usage, label, mappedAtCreation = false }) {
    const buffer = { size, usage, label, mapped: mappedAtCreation, destroyed: false, destroy() { this.destroyed = true; this.mapped = false; },
      getMappedRange() { assert.ok(this.mapped, 'only a mapped buffer is written'); return contents.get(this).buffer; }, unmap() { this.mapped = false; },
      async mapAsync() { await new Promise(resolve => setTimeout(resolve, 1)); if (this.destroyed) throw new Error('destroyed'); this.mapped = true; } };
    contents.set(buffer, new Uint8Array(size));
    return buffer;
  },
};
setDevice(device, { platformConfig: null });

const EXPERTS = 6, PLANES = { gate_up_proj: 16, gate_up_proj_scale: 4, down_proj: 8, down_proj_scale: 4 };
const NAMES = Object.keys(PLANES);
const shard = [], locations = new Map();
const add = (name, dtype, shape, bytes) => {
  // Every other tensor is split between two spans, so an expert can cross them.
  const offset = shard.length, cut = locations.size % 2 ? Math.floor(bytes.length / 2) + 1 : 0;
  shard.push(...bytes);
  locations.set(name, cut
    ? { dtype, shape, size: bytes.length, role: 'expert', spans: [{ shardIndex: 0, offset, size: cut }, { shardIndex: 0, offset: offset + cut, size: bytes.length - cut }] }
    : { dtype, shape, size: bytes.length, role: 'expert', shardIndex: 0, offset });
};
const valueOf = (layer, plane, expert, index) => (layer * 97 + plane * 31 + expert * 7 + index) & 255;
for (let layer = 0; layer < 6; layer++) {
  const dtype = layer < 4 ? 'U8' : 'F8_E4M3';
  NAMES.forEach((name, plane) => add(`model.layers.${layer}.mlp.experts.${name}`, name.endsWith('scale') ? 'F8_E4M3' : dtype, [EXPERTS],
    Array.from({ length: EXPERTS * PLANES[name] }, (_, at) => valueOf(layer, plane, Math.floor(at / PLANES[name]), at % PLANES[name]))));
}
let reads = 0, failNext = false;
const readRange = async (index, offset, length) => {
  assert.equal(index, 0); reads += 1;
  await new Promise(resolve => setTimeout(resolve, (offset * 7) % 3));
  if (failNext) { failNext = false; throw new Error('disk error'); }
  return Uint8Array.from(shard.slice(offset, offset + length));
};
const EXPERT_BYTES = 32, amaxOf = layer => [0, 1].map(side => Float32Array.from({ length: EXPERTS }, (_, expert) => layer * 100 + side * 10 + expert));

{ // A range that crosses spans arrives whole.
  const crossing = [...locations.entries()].find(([, value]) => value.spans);
  assert.deepEqual([...await readTensorRange(readRange, crossing[1], 1, crossing[1].size - 2)],
    shard.slice(crossing[1].spans[0].offset + 1, crossing[1].spans[0].offset + crossing[1].size - 1));
  await assert.rejects(readTensorRange(readRange, crossing[1], 1, crossing[1].size), /outside/);
}
{ // Memory is shared by size, a layer always fits, and a budget that cannot hold one is refused.
  const plans = planInkling2ExpertPool(locations, { cacheBytes: 27 * EXPERT_BYTES, maxBindingBytes: 1 << 20 });
  assert.deepEqual(plans.map(({ id, slots, layers }) => [id, slots, layers]), [['U8', 18, [0, 1, 2, 3]], ['F8_E4M3', 9, [4, 5]]]);
  assert.throws(() => planInkling2ExpertPool(locations, { cacheBytes: 12 * EXPERT_BYTES, maxBindingBytes: 1 << 20 }), /one layer needs 6/);
  assert.throws(() => planInkling2ExpertPool(locations, { cacheBytes: 1 << 20, maxBindingBytes: 5 * 16 }), /one layer needs 6/);
}

const gpuBuffers = new Set();
const pool = new Inkling2ExpertPool({ device, layerOrder: [0, 1, 2, 3, 4, 5], tensorLocations: locations, readRange, gpuBuffers, config: { enabled: true, cacheBytes: 18 * EXPERT_BYTES, readConcurrency: 3 } });
const layers = [0, 1, 2, 3].map(layer => pool.openLayer(layer, 'U8', amaxOf(layer)));
layers.push(pool.openLayer(4, 'F8_E4M3', []), pool.openLayer(5, 'F8_E4M3', []));
assert.equal(gpuBuffers.size, 10, 'four planes per format and two outer scales');
assert.equal(layers[0].planes[0], layers[2].planes[0], 'layers of a format share their planes');

async function check(layer, routes) {
  const slots = await layers[layer].place(Uint32Array.from(routes));
  assert.equal(slots.length, routes.length);
  routes.forEach((expert, at) => {
    NAMES.forEach((name, plane) => {
      const size = PLANES[name], held = contents.get(layers[layer].planes[plane]);
      assert.deepEqual([...held.subarray(slots[at] * size, (slots[at] + 1) * size)], Array.from({ length: size }, (_, index) => valueOf(layer, plane, expert, index)),
        `layer ${layer} expert ${expert} ${name}`);
    });
    layers[layer].amax.forEach((buffer, side) => {
      const held = contents.get(buffer);
      assert.equal(new Float32Array(held.buffer, held.byteOffset, held.byteLength >> 2)[slots[at]], amaxOf(layer)[side][expert]);
    });
  });
}
let seed = 7;
const random = limit => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return (seed >> 8) % limit; };
for (let step = 0; step < 300; step++) {
  const layer = step % 6;
  await check(layer, Array.from({ length: 1 + random(12) }, () => random(EXPERTS)));
}
const stats = pool.getStats();
assert.ok(stats.evictions > 0 && stats.hits > 0, 'the run both reused and evicted experts');
assert.equal(stats.requested, stats.hits + stats.misses);
assert.equal(stats.bytesRead, stats.misses * EXPERT_BYTES);

{ // Resident experts cost no read.
  await check(1, [2, 4]);
  const before = reads;
  await check(1, [4, 2, 4]);
  assert.equal(reads, before);
}
{ // A failed read fails the step, and the next step recovers with the right bytes.
  await check(0, [0, 1, 2, 3, 4, 5]); await check(1, [0, 1, 2, 3, 4, 5]); await check(2, [0, 1, 2, 3, 4, 5]);
  failNext = true;
  await assert.rejects(layers[0].place(Uint32Array.from([0, 1, 2, 3, 4, 5])), /disk error/);
  for (let round = 0; round < 6; round++) await check(round % 3, [5, 4, 3, 2, 1, 0]);
}
await assert.rejects(layers[0].place(Uint32Array.from([EXPERTS])), /routed to expert 6 of 6/);
{ // One upload buffer per reading lane serves every read, and closing the pool frees them.
  const uploads = () => [...contents.keys()].filter(({ label, destroyed }) => label === 'inkling2_expert_upload' && !destroyed);
  assert.equal(uploads().length, 3);
  pool.close();
  assert.equal(uploads().length, 0);
}

{ // A prompt that needs every expert of looped layers keeps some of them between passes; evicting the oldest keeps none.
  const every = Uint32Array.from({ length: EXPERTS }, (_, expert) => expert), order = [0, 1, 2, 3, 1, 2, 3, 1, 2, 3];
  const looped = new Inkling2ExpertPool({ device, tensorLocations: locations, readRange, gpuBuffers: new Set(), layerOrder: order,
    config: { enabled: true, cacheBytes: 18 * EXPERT_BYTES, readConcurrency: 3 } });
  const opened = [0, 1, 2, 3].map(layer => looped.openLayer(layer, 'U8', amaxOf(layer)));
  for (const layer of order) await opened[layer].place(every);
  const { slots } = looped.getStats().groups[0];
  assert.equal(slots, 12, 'two of the four layers fit');
  assert.equal(looped.getStats().hits, 3 * EXPERTS, 'half of the six later visits find their layer still resident');
}
{ // An expert its layer no longer routes to is given up before an older one that is still in use.
  const small = new Inkling2ExpertPool({ device, tensorLocations: locations, readRange, gpuBuffers: new Set(), layerOrder: [0, 1, 2, 1, 2, 3],
    config: { enabled: true, cacheBytes: 18 * EXPERT_BYTES, readConcurrency: 1 } });
  const opened = [0, 1, 2, 3].map(layer => small.openLayer(layer, 'U8', amaxOf(layer)));
  const step = (layer, ...experts) => opened[layer].place(Uint32Array.from(experts));
  await step(0, 0, 1, 2, 3); await step(1, 0, 1, 2, 3); await step(2, 0, 1); await step(1, 4, 5); await step(2, 2, 3); await step(3, 0, 1);
  assert.equal(small.getStats().evictions, 4);
  await step(0, 0, 1, 2, 3);
  assert.equal(small.getStats().hits, 4, 'layer 0 still holds what it used for the previous token');
}
{
  const clock = createLayerClock([0, 1, 2, 1, 2, 3]);
  clock.enter(0); assert.deepEqual([1, 2, 3, 0].map(clock.stepsUntil), [1, 2, 5, 6]);
  clock.enter(1); clock.enter(2); clock.enter(1); assert.deepEqual([1, 2, 3, 0].map(clock.stepsUntil), [4, 1, 2, 3]);
  assert.deepEqual([1, 2, 3].map(clock.visit), [2, 1, 0]);
  assert.throws(() => clock.enter(7), /not in the execution order/);
}
assert.throws(() => pool.openLayer(4, 'U8', []), /no U8 experts/);
assert.equal(validateInkling2PoolConfig(DEFAULT_EXPERT_CACHE_CONFIG.inkling2Pool).enabled, false, 'off unless asked for');
assert.throws(() => validateInkling2PoolConfig({ enabled: true, cacheBytes: 0, readConcurrency: 1 }), /cacheBytes/);
console.log('ok inkling2 expert pool');
