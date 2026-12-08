import { getRuntimeConfig, setRuntimeConfig } from '../../src/config/runtime.js';
import { prepareRoutedExperts, getRoutedExpertLayerCount } from '../../src/loader/experts/loader-bindings.js';
import { ggufBlockSourceBytes } from '../../src/formats/gguf/block-storage.js';
import assert from 'node:assert/strict';
import { compactExpertCapacity } from '../../src/loader/experts/compact-expert-cache.js';
import { RoutedExpertCache } from '../../src/loader/experts/routed-expert-cache.js';
import { planRoutedExpertBank } from '../../src/loader/experts/routed-expert-plan.js';
import { validateQwen35RoutedConfig } from "../../src/config/schema/runtime/loading.schema.js";

globalThis.GPUBufferUsage ??= { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8 };
class FakeBuffer {
  constructor(size, usage) { this.size = size; this.usage = usage; this.data = new Uint8Array(size); this.destroyed = false; }
  destroy() { this.destroyed = true; }
}
function device() {
  const buffers = [];
  const gpu = {
    limits: { maxBufferSize: 16 * 1024 ** 2, maxStorageBufferBindingSize: 16 * 1024 ** 2 },
    createBuffer({ size, usage }) { const buffer = new FakeBuffer(size, usage); buffers.push(buffer); return buffer; },
    createCommandEncoder() {
      const commands = [];
      return {
        copyBufferToBuffer(from, start, to, end, bytes) { commands.push(() => {
          assert(!from.destroyed && !to.destroyed, 'no retired buffer can be used');
          to.data.set(from.data.subarray(start, start + bytes), end);
        }); },
        finish() { return commands; },
      };
    },
    queue: {
      onSubmittedWorkDone: async () => {},
      writeBuffer(buffer, offset, bytes) { assert(!buffer.destroyed); buffer.data.set(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength), offset); },
      submit(batch) { for (const commands of batch) for (const command of commands) command(); },
    },
  };
  return { gpu, buffers };
}
function fixture(separate = false, intermediate = 256, native = false, direct = false, evictionPolicy = 'lru') {
  const manifest = { architecture: { numLayers: 3, hiddenSize: 256 },
    moeConfig: { expertFormat: 'qwen3_5', numExperts: 4, expertIntermediateSize: intermediate } };
  const locations = new Map(), shards = new Map();
  for (let layer = 0; layer < 3; layer++) {
    for (const [kind, shape] of (separate ? [['gate', [4, intermediate, 256]], ['up', [4, intermediate, 256]], ['down', [4, 256, intermediate]]]
      : [['gate_up', [4, 2 * intermediate, 256]], ['down', [4, 256, intermediate]]])) {
      const dtype = native ? (kind === 'down' ? 'Q4_1' : 'Q4_0') : 'Q4_K';
      const bytes = native ? ggufBlockSourceBytes(shape, dtype) : shape[0] * shape[1] * Math.ceil(shape[2] / 256) * 144;
      const shard = shards.size, data = new Uint8Array(bytes);
      for (let expert = 0; expert < 4; expert++) data.fill(1 + layer * 16 + expert * 3 + shard, expert * bytes / 4, (expert + 1) * bytes / 4);
      shards.set(shard, data);
      locations.set(separate ? `blk.${layer}.ffn_${kind}_exps.weight` : `model.language_model.layers.${layer}.mlp.experts.${kind}_proj`,
        { shape, size: bytes, dtype, layout: 'row', shardIndex: shard, offset: 0 });
    }
  }
  const cacheBytes = [...locations.values()].slice(0, separate ? 3 : 2).reduce((sum, plane) => sum + plane.size / 4, 0) * 2;
  const policy = { enabled: true, evictionPolicy, storageMode: 'payload-copy', compactLayerBytes: null, compactPrefillBytes: 0, compactPrefillReuse: 'none', prefillCompactAdmission: 'none', sourceReadMode: 'plane-serial', prefillUploadMode: 'expert-copy', cacheBytes, hostCacheBytes: 0, hostCacheAdmission: 'all', hostCacheAdmissionPhase: 'all', stagingBytes: 8192, readConcurrency: 2,
    routeChunkTokens: 2, gpuBudgetBytes: 16 * 1024 ** 2, reserveBytes: 1024 ** 2 };
  const { gpu, buffers } = device(), reads = [], destinations = new Set();
  let readHook = async () => {};
  const cache = new RoutedExpertCache({ device: gpu, policy, compactLayerCount: 3, numLayers: 3, numExperts: 4, otherGpuBytes: () => 0,
    readRangeInto: direct ? async (shard, offset, destination, signal) => {
      destinations.add(destination.buffer);
      reads.push({ shard, offset, bytes: destination.byteLength });
      await readHook(signal);
      destination.set(shards.get(shard).subarray(offset, offset + destination.byteLength));
      return destination.byteLength;
    } : undefined,
    readRange: async (shard, offset, bytes, signal) => {
      reads.push({ shard, offset, bytes });
      await readHook(signal);
      return shards.get(shard).slice(offset, offset + bytes).buffer;
    } });
  return { manifest, locations, shards, policy, gpu, buffers, reads, destinations, cache,
    setReadHook(value) { readHook = value; }, plan(layer) { return planRoutedExpertBank(manifest, locations, layer); } };
}

{
  const f = fixture(), plan = f.plan(0);
  f.policy.hostCacheBytes = plan.expertBytes * 6;
  await f.cache.prepare(plan, [2]);
  await f.cache.prepare(f.plan(1), [0]);
  await f.cache.prepare(f.plan(2), [0]);
  const sourceBytes = f.cache.getStats().sourceReadBytes;
  const restored = await f.cache.prepare(plan, [2]);
  assert.equal(f.cache.getStats().sourceReadBytes, sourceBytes, 'GPU eviction can recover the exact assembled host payload without source reads');
  assert.equal(f.cache.getStats().hostCacheHits, 1);
  for (const plane of plan.planes) {
    assert.deepEqual(restored[plane.role].buffer.data.slice(2 * plane.expertBytes, 3 * plane.expertBytes),
      f.shards.get(plane.location.shardIndex).slice(2 * plane.expertBytes, 3 * plane.expertBytes));
  }
  assert.equal(f.cache.getStats().hostReservedBytes, 0);
  await f.cache.destroy();
  assert.equal(f.cache.getStats().hostCacheBytes, 0);
}

{
  const f = fixture(), plan = f.plan(0);
  f.policy.hostCacheBytes = plan.expertBytes * 6;
  f.policy.hostCacheAdmission = 'repeat-read';
  await f.cache.prepare(plan, [2]);
  assert.equal(f.cache.getStats().hostCacheBytes, 0, 'first-use payload is not retained');
  assert.equal(f.cache.getStats().hostAdmissionSkips, 1);
  await f.cache.prepare(f.plan(1), [0]); await f.cache.prepare(f.plan(2), [0]);
  await f.cache.prepare(plan, [2]);
  assert(f.cache.getStats().hostCacheBytes > 0, 'the second source read admits the expert');
  await f.cache.prepare(f.plan(1), [0]); await f.cache.prepare(f.plan(2), [0]);
  const bytes = f.cache.getStats().sourceReadBytes;
  await f.cache.prepare(plan, [2]);
  assert.equal(f.cache.getStats().sourceReadBytes, bytes);
  assert.equal(f.cache.getStats().hostCacheHits, 1);
  await f.cache.destroy();
}

{
  const f = fixture(), plan = f.plan(0);
  f.policy.hostCacheBytes = plan.expertBytes * 2;
  for (const layer of [0, 1, 2, 0]) await f.cache.prepare(f.plan(layer), [0, 1]);
  const stats = f.cache.getStats();
  assert(stats.hostEvictions > 0);
  assert(stats.peakHostOwnedOrReservedBytes <= f.policy.hostCacheBytes);
  assert.equal(stats.hostReservedBytes, 0);
  await f.cache.destroy();
}

{
  const f = fixture(), plan = f.plan(0);
  f.policy.hostCacheBytes = plan.expertBytes * 2;
  f.setReadHook(async () => { throw new Error('source read failed'); });
  await assert.rejects(f.cache.prepare(plan, [0]), /source read failed/);
  assert.equal(f.cache.getStats().hostCacheBytes, 0, 'partial payloads never enter the host cache');
  assert.equal(f.cache.getStats().hostReservedBytes, 0, 'failed source reads release their host reservation');
  await f.cache.destroy();
}

{
  const f = fixture(), plan = f.plan(0);
  const weights = await f.cache.prepare(plan, [3, 1, 3]);
  assert.equal(f.cache.getStats().sourceReadBytes, 2 * plan.expertBytes, 'only two selected Q4K payloads, including block metadata');
  assert.equal(f.cache.getStats().uploadBytes, 2 * plan.expertBytes);
  assert(f.cache.getStats().peakStagingBytes <= f.policy.stagingBytes);
  for (const plane of plan.planes) {
    for (const expert of [1, 3]) {
      const begin = expert * plane.expertBytes;
      assert.deepEqual(weights[plane.role].buffer.data.slice(begin, begin + plane.expertBytes),
        f.shards.get(plane.location.shardIndex).slice(begin, begin + plane.expertBytes), 'all packed bytes retain original expert offsets');
    }
    const requested = f.reads.filter(r => r.shard === plane.location.shardIndex);
    assert(requested.every(r => [1, 3].some(id => r.offset >= id * plane.expertBytes && r.offset + r.bytes <= (id + 1) * plane.expertBytes)));
  }
  const reads = f.reads.length;
  await f.cache.prepare(plan, [1, 3]);
  assert.equal(f.reads.length, reads, 'a prepared layer deduplicates across prefill chunks');
  await f.cache.prepare(f.plan(1), [0]);
  assert(f.cache.getStats().evictions > 0);
  assert(f.cache.getStats().cacheBytes <= f.policy.cacheBytes);
  await f.cache.destroy();
  assert(f.buffers.every(b => b.destroyed));
}

{
  const f = fixture();
  f.policy.cacheBytes *= 3;
  await f.cache.prepare(f.plan(0), [2]);
  await f.cache.prepare(f.plan(1), [0]);
  const bytes = f.cache.getStats().sourceReadBytes;
  await f.cache.prepare(f.plan(0), [2]);
  assert.equal(f.cache.getStats().sourceReadBytes, bytes, 'a hot expert survives another layer without another source read');
  assert.equal(f.cache.getStats().cacheHits, 1);
  await f.cache.destroy();
}

{
  const f = fixture(), controller = new AbortController();
  f.policy.hostCacheBytes = f.plan(0).expertBytes * 2;
  let unblock;
  const gate = new Promise(resolve => { unblock = resolve; });
  f.setReadHook(async () => gate);
  const operation = f.cache.prepare(f.plan(0), [0, 1], controller.signal);
  operation.catch(() => {});
  while (!f.reads.length) await new Promise(resolve => setImmediate(resolve));
  assert(f.cache.getStats().hostReservedBytes > 0);
  controller.abort(new DOMException('cancelled', 'AbortError'));
  let settled = false;
  operation.finally(() => { settled = true; }).catch(() => {});
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(settled, false, 'cancellation retains ownership until reads settle');
  unblock();
  await assert.rejects(operation, error => error.name === 'AbortError');
  assert.equal(f.cache.getStats().hostCacheBytes, 0, 'cancelled partial payloads cannot be reused');
  assert.equal(f.cache.getStats().hostReservedBytes, 0);
  f.setReadHook(async () => {});
  const retried = await f.cache.prepare(f.plan(0), [0]);
  const plane = f.plan(0).planes[0];
  assert.deepEqual(retried[plane.role].buffer.data.slice(0, plane.expertBytes),
    f.shards.get(plane.location.shardIndex).slice(0, plane.expertBytes));
  await f.cache.destroy();
  assert.equal(f.cache.getStats().hostCacheBytes, 0);
  assert(f.buffers.every(b => b.destroyed));
}

{
  const f = fixture();
  await f.cache.prepare(f.plan(0), [0, 1]);
  const cached = f.buffers.filter(b => b.size === f.plan(0).expertBytes);
  let unblock;
  const fence = new Promise(resolve => { unblock = resolve; });
  f.gpu.queue.onSubmittedWorkDone = () => fence;
  const controller = new AbortController();
  const operation = f.cache.prepare(f.plan(1), [2], controller.signal);
  operation.catch(() => {});
  for (let turn = 0; turn < 50 && f.cache.getStats().evictionFenceWaits === 0; turn++) {
    await new Promise(resolve => setImmediate(resolve));
  }
  assert.equal(f.cache.getStats().evictionFenceWaits, 1, 'the earlier preparation fence cannot cover copies submitted after its snapshot');
  controller.abort(new DOMException('cancelled', 'AbortError'));
  assert(cached.every(b => !b.destroyed), 'a cancelled miss cannot evict buffers before their GPU work completes');
  f.gpu.queue.onSubmittedWorkDone = async () => {};
  unblock();
  await assert.rejects(operation, error => error.name === 'AbortError');
  await f.cache.destroy();
}

{
  const f = fixture();
  f.setReadHook(async () => { throw new Error('source read failed'); });
  await assert.rejects(f.cache.prepare(f.plan(0), [0]), /source read failed/);
  await f.cache.destroy();
  assert(f.buffers.every(b => b.destroyed));
  assert.throws(() => validateQwen35RoutedConfig({ enabled: true, evictionPolicy: 'lru', storageMode: 'payload-copy', compactLayerBytes: null, compactPrefillBytes: 0, compactPrefillReuse: 'none', prefillCompactAdmission: 'none', sourceReadMode: 'plane-serial', prefillUploadMode: 'expert-copy' }), /cacheBytes/);
  assert.throws(() => f.plan(9), /declared Qwen/);
  f.locations.values().next().value.sourceTransform = { kind: 'unexpected' };
  assert.throws(() => f.plan(0), /untransformed/);
}
console.log('Routed expert cache: range extents, identity, hot reuse, budgets, cancellation, eviction fences and failure cleanup passed.');

{
  const f = fixture(false, 384), plan = f.plan(0);
  const weights = await f.cache.prepare(plan, [2]);
  const down = plan.planes.find(p => p.role === 'down');
  assert.deepEqual(weights.down.shape, [4, 256, 384]);
  assert.equal(down.expertBytes, 256 * 2 * 144, 'Q4K padding belongs to each row, not the whole matrix');
  assert.deepEqual(weights.down.buffer.data.slice(2 * down.expertBytes, 3 * down.expertBytes),
    f.shards.get(down.location.shardIndex).slice(2 * down.expertBytes, 3 * down.expertBytes));
  await f.cache.destroy();
}

{
  const f = fixture(true), plan = f.plan(0);
  const weights = await f.cache.prepare(plan, [2]);
  assert(weights.gate && weights.up && !weights.gateUp);
  assert.equal(f.cache.getStats().sourceReadBytes, plan.expertBytes);
  await f.cache.destroy();
}

{
  const f = fixture(), plan = f.plan(0), plane = plan.planes[0];
  const original = f.shards.get(plane.location.shardIndex), cut = plane.expertBytes + 100;
  f.shards.set(100, original.slice(0, cut));
  f.shards.set(101, original.slice(cut));
  plane.location.spans = [{ shardIndex: 100, offset: 0, size: cut }, { shardIndex: 101, offset: 0, size: original.length - cut }];
  const weights = await f.cache.prepare(plan, [1]);
  assert.deepEqual(weights.gateUp.buffer.data.slice(plane.expertBytes, 2 * plane.expertBytes), original.slice(plane.expertBytes, 2 * plane.expertBytes));
  await f.cache.destroy();
}

{
  const f = fixture();
  f.policy.hostCacheBytes = f.plan(0).expertBytes * 2;
  let unblock;
  const gate = new Promise(resolve => { unblock = resolve; });
  f.setReadHook(async () => gate);
  const running = f.cache.prepare(f.plan(0), [0]);
  running.catch(() => {});
  while (!f.reads.length) await new Promise(resolve => setImmediate(resolve));
  const closing = f.cache.destroy();
  await new Promise(resolve => setImmediate(resolve));
  assert(f.buffers.some(b => !b.destroyed), 'unload retains resources until its cancelled read settles');
  unblock();
  await assert.rejects(running, error => error.name === 'AbortError');
  await closing;
  assert(f.buffers.every(b => b.destroyed));
  assert.equal(f.cache.getStats().hostCacheBytes, 0);
  assert.equal(f.cache.getStats().hostReservedBytes, 0);
}

{
  const f = fixture();
  await f.cache.prepare(f.plan(0), [0]);
  const buffer = f.buffers[0], destroy = buffer.destroy.bind(buffer);
  buffer.destroy = () => { throw new Error('GPU destroy failed'); };
  await assert.rejects(f.cache.destroy(), AggregateError);
  assert(f.cache.getStats().residentBytes > 0, 'failed cleanup retains its owner for retry');
  buffer.destroy = destroy;
  await f.cache.destroy();
  assert.equal(f.cache.getStats().residentBytes, 0);
}

{
  const f = fixture(), plan = f.plan(0);
  await f.cache.prepare(plan, [1]);
  f.policy.gpuBudgetBytes = f.policy.reserveBytes + plan.bankBytes;
  await f.cache.prepare(plan, [1]);
  assert.equal(f.cache.getStats().cacheBytes, 0, 'a working-bank hit still preserves the activation/KV reserve');
  assert.equal(f.cache.getStats().workingHits, 1);
  await f.cache.destroy();
}

{
  const f = fixture(), create = f.gpu.createBuffer.bind(f.gpu);
  let calls = 0;
  f.gpu.createBuffer = options => {
    if (++calls === 2) throw new Error('GPU allocation failed');
    return create(options);
  };
  await assert.rejects(f.cache.prepare(f.plan(0), [0]), /GPU allocation failed/);
  await f.cache.destroy();
  assert(f.buffers.every(b => b.destroyed), 'partial working-bank allocation remains owned and is destroyed');
}

{
  const f = fixture(), failure = new Error('GPU queue lost');
  f.gpu.queue.onSubmittedWorkDone = async () => { throw failure; };
  await assert.rejects(f.cache.prepare(f.plan(0), [0]), error =>
    error === failure || (error instanceof AggregateError && error.errors.includes(failure)));
  f.gpu.queue.onSubmittedWorkDone = async () => {};
  await f.cache.destroy();
  assert(f.buffers.every(b => b.destroyed));
}

{
  const f = fixture(true, 256, true), plan = f.plan(0);
  assert.deepEqual(plan.planes.map(plane => plane.dtype), ['q4_0', 'q4_0', 'q4_1']);
  assert.deepEqual(plan.planes.map(plane => plane.expertBytes), [256 * 256 / 32 * 18, 256 * 256 / 32 * 18, 256 * 256 / 32 * 20]);
  const weights = await f.cache.prepare(plan, [1, 3]);
  assert.equal(f.cache.getStats().sourceReadBytes, 2 * plan.expertBytes);
  for (const plane of plan.planes) {
    assert.equal(weights[plane.role].dtype, plane.dtype);
    for (const id of [1, 3]) assert.deepEqual(
      weights[plane.role].buffer.data.slice(id * plane.expertBytes, (id + 1) * plane.expertBytes),
      f.shards.get(plane.location.shardIndex).slice(id * plane.expertBytes, (id + 1) * plane.expertBytes));
  }
  const before = f.cache.getStats().sourceReadBytes;
  await f.cache.prepare(plan, [1, 3]);
  assert.equal(f.cache.getStats().sourceReadBytes, before);
  assert(f.cache.getStats().peakAccountedGpuBytes <= f.policy.gpuBudgetBytes - f.policy.reserveBytes);
  assert(f.cache.getStats().peakStagingBytes <= f.policy.stagingBytes);
  await f.cache.destroy();
  assert(f.buffers.every(buffer => buffer.destroyed));
  const down = plan.planes.find(plane => plane.role === 'down');
  down.location.size -= 4;
  assert.throws(() => f.plan(0), /extent/);
}

{
  const f = fixture(), plan = f.plan(0);
  await f.cache.prepare(plan, [0, 1]);
  await f.cache.prepare(f.plan(1), [0, 1]);
  const stats = f.cache.getStats();
  assert.equal(stats.evictionFenceWaits, 0, 'the next preparation already fenced both old payload copies');
  assert.equal(stats.evictionFenceSkips, 2, 'completed LRU payloads need no second queue fence');
  assert.equal(stats.evictions, 2);
  assert(stats.peakAccountedGpuBytes <= f.policy.gpuBudgetBytes - f.policy.reserveBytes);
  await f.cache.destroy();
}

{
  const f = fixture();
  await f.cache.prepare(f.plan(0), [0, 1]);
  const allocations = f.buffers.length;
  const oldPayloads = f.buffers.slice(-2);
  await f.cache.prepare(f.plan(1), [0, 1]);
  assert.equal(f.buffers.length, allocations, 'exact-size completed victims replace payloads without allocation');
  assert(oldPayloads.every(buffer => !buffer.destroyed), 'transferred payloads stay owned');
  assert.equal(f.cache.getStats().bufferReuses, 2);
  for (const [index, plane] of f.plan(1).planes.entries()) {
    const working = f.buffers[index];
    const source = f.shards.get(plane.location.shardIndex);
    assert.deepEqual(working.data.slice(0, 2 * plane.expertBytes), source.slice(0, 2 * plane.expertBytes));
  }
  await f.cache.destroy();
  assert(f.buffers.every(buffer => buffer.destroyed), 'reused resources retire on unload');
}

{
  const f = fixture();
  f.policy.cacheBytes *= 2;
  await f.cache.prepare(f.plan(0), [0, 1]);
  await f.cache.prepare(f.plan(1), [0, 1]);
  const before = f.cache.getStats();
  await f.cache.prepare(f.plan(0), [0, 1, 2]);
  const after = f.cache.getStats();
  assert.equal(after.hitBatchSubmissions - before.hitBatchSubmissions, 1);
  assert.equal(after.batchedHitExperts - before.batchedHitExperts, 2);
  assert.equal(after.expertCopySubmissions - before.expertCopySubmissions, 2, 'two hits use one submit; one miss retains its own submit');
  assert.equal(after.cacheHits - before.cacheHits, 2);
  assert.equal(after.cacheMisses - before.cacheMisses, 1);
  for (const [index, plane] of f.plan(0).planes.entries()) {
    assert.deepEqual(f.buffers[index].data.slice(0, 3 * plane.expertBytes),
      f.shards.get(plane.location.shardIndex).slice(0, 3 * plane.expertBytes));
  }
  await f.cache.destroy();
  assert(f.buffers.every(buffer => buffer.destroyed));
}

{
  const f = fixture();
  f.policy.cacheBytes *= 2;
  await f.cache.prepare(f.plan(0), [0, 1]);
  await f.cache.prepare(f.plan(1), [0, 1]);
  const submit = f.gpu.queue.submit;
  f.gpu.queue.submit = () => { throw new Error('hit batch submit failed'); };
  await assert.rejects(f.cache.prepare(f.plan(0), [0, 1]), /hit batch submit failed/);
  f.gpu.queue.submit = submit;
  await f.cache.prepare(f.plan(2), [0, 1, 2, 3]);
  assert(f.cache.getStats().evictions >= 4, 'failed batch releases every pin for subsequent eviction');
  await f.cache.destroy();
  assert(f.buffers.every(buffer => buffer.destroyed));
}

{
  const f = fixture(), plan = f.plan(0);
  f.policy.hostCacheBytes = plan.expertBytes * 2;
  f.policy.hostCacheAdmissionPhase = 'decode';
  assert.throws(() => f.cache.prepare(plan, [0]), /explicit prefill or decode/);
  await f.cache.prepare(plan, [0, 1], undefined, 'decode');
  const retained = f.cache.getStats().hostCacheBytes;
  await f.cache.prepare(f.plan(1), [0, 1], undefined, 'prefill');
  assert.equal(f.cache.getStats().hostCacheBytes, retained);
  assert.equal(f.cache.getStats().hostEvictions, 0, 'prefill misses cannot evict retained decode payloads');
  const source = f.cache.getStats().sourceReadBytes;
  await f.cache.prepare(plan, [0], undefined, 'prefill');
  assert.equal(f.cache.getStats().sourceReadBytes, source, 'one-token prefill can reuse retained decode payload');
  assert.equal(f.cache.getStats().hostPrefillAdmissionSkips, 2);
  assert.equal(f.cache.getStats().hostPrefillAdmissions, 0);
  assert.equal(f.cache.getStats().hostDecodeAdmissions, 2);
  await f.cache.destroy();
}

{
  const f = fixture();
  f.policy.hostCacheBytes = f.plan(0).expertBytes * 2;
  f.policy.hostCacheAdmission = 'repeat-read';
  f.policy.hostCacheAdmissionPhase = 'decode';
  const sweepPrefill = async () => {
    await f.cache.prepare(f.plan(1), [0], undefined, 'prefill');
    await f.cache.prepare(f.plan(2), [0], undefined, 'prefill');
  };
  await f.cache.prepare(f.plan(0), [0], undefined, 'prefill');
  await sweepPrefill();
  await f.cache.prepare(f.plan(0), [0], undefined, 'decode');
  assert.equal(f.cache.getStats().hostCacheBytes, 0, 'one-token prefill must not seed repeat-read admission');
  await sweepPrefill();
  await f.cache.prepare(f.plan(0), [0], undefined, 'decode');
  assert.equal(f.cache.getStats().hostDecodeAdmissions, 1, 'second decode read admits normally');
  await f.cache.destroy();
}

{
  const f = fixture();
  let forwarded;
  // A loader always owns a shard cache; this one has no verified range lease, so no release gate applies.
  const loader = { manifest: f.manifest, tensorLocations: f.locations, shardCache: {},
    getRoutedExpertPolicy: () => f.policy,
    routedExpertCache: { prepare: async (...args) => { forwarded = args; return {}; } } };
  await prepareRoutedExperts(loader, 0, [1], undefined, 'prefill');
  assert.equal(forwarded[3], 'prefill', 'loader forwards one-token prefill explicitly rather than guessing decode');
}

{
  const prior = getRuntimeConfig();
  const f = fixture();
  assert.deepEqual(f.cache.getStats().phaseProfiles, {}, 'disabled profiling creates no buckets');
  try {
    setRuntimeConfig({ shared: { debug: { profiler: { enabled: true } } } });
    await f.cache.prepare(f.plan(0), [0, 1], undefined, 'prefill');
    const before = f.cache.getStats();
    await f.cache.prepare(f.plan(1), [0], undefined, 'decode');
    const after = f.cache.getStats();
    assert.equal(after.phaseProfiles.prefill.preparations, 1);
    assert.equal(after.phaseProfiles.decode.preparations, 1);
    assert.equal(after.phaseProfiles.prefill.counters.sourceReadBytes, before.sourceReadBytes);
    assert.equal(after.phaseProfiles.decode.counters.sourceReadBytes, after.sourceReadBytes - before.sourceReadBytes);
    assert(after.phaseProfiles.prefill.prepareWallMs >= 0);
    assert(after.phaseProfiles.prefill.synchronizationWaitMs >= 0);
    assert(after.phaseProfiles.prefill.peakGpuResidentBytes > 0);
    assert(after.phaseProfiles.prefill.peakStagingBytes > 0);
    after.phaseProfiles.decode.counters.sourceReadBytes = -1;
    assert(f.cache.getStats().phaseProfiles.decode.counters.sourceReadBytes >= 0, 'profile snapshots are detached');
    setRuntimeConfig(prior);
    const profiles = f.cache.getStats().phaseProfiles;
    await f.cache.prepare(f.plan(2), [0], undefined, 'decode');
    assert.deepEqual(f.cache.getStats().phaseProfiles, profiles, 'disabled profiling stops attribution');
  } finally { setRuntimeConfig(prior); await f.cache.destroy(); }
}

{
  const old = fixture(true, 256, true), direct = fixture(true, 256, true, true);
  try {
    const a = await old.cache.prepare(old.plan(0), [0, 2], undefined, 'decode');
    const b = await direct.cache.prepare(direct.plan(0), [0, 2], undefined, 'decode');
    for (const role of ['gate', 'up', 'down']) assert.deepEqual(a[role].buffer.data, b[role].buffer.data);
    assert.deepEqual(old.reads, direct.reads, 'readInto preserves source ranges and ordering');
    assert.equal(old.cache.getStats().sourceReadBytes, direct.cache.getStats().sourceReadBytes);
    assert.equal(old.cache.getStats().uploadBytes, direct.cache.getStats().uploadBytes);
    assert.equal(old.cache.getStats().sourceReadIntoBytes, 0);
    assert.equal(direct.cache.getStats().sourceReadIntoBytes, direct.cache.getStats().sourceReadBytes);
  } finally { await old.cache.destroy(); await direct.cache.destroy(); }
}

{
  const f = fixture(true, 256, true);
  const firstPlan = f.plan(0);
  const nextDown = f.locations.get('blk.1.ffn_down_exps.weight');
  nextDown.dtype = 'Q4_0';
  nextDown.size = ggufBlockSourceBytes(nextDown.shape, nextDown.dtype);
  const nextPlan = f.plan(1);
  const first = await f.cache.prepare(firstPlan, [0, 1]);
  const before = f.cache.getStats();
  const second = await f.cache.prepare(nextPlan, [0, 1]);
  assert.equal(second.gate.buffer, first.gate.buffer);
  assert.equal(second.up.buffer, first.up.buffer);
  assert.equal(second.down.buffer, first.down.buffer, 'larger capacity survives the dtype transition');
  assert(!first.down.buffer.destroyed);
  assert(!first.gate.buffer.destroyed && !first.up.buffer.destroyed);
  assert.equal(second.down.dtype, 'q4_0', 'fresh typed view follows current source');
  const after = f.cache.getStats();
  assert.equal(after.workingBufferAllocations - before.workingBufferAllocations, 0);
  assert.equal(after.workingBufferReuses - before.workingBufferReuses, 3);
  assert.equal(after.workingBytes, firstPlan.bankBytes, 'account actual retained capacity, not logical bytes');
  for (const plane of nextPlan.planes) assert.deepEqual(
    second[plane.role].buffer.data.slice(0, 2 * plane.expertBytes),
    f.shards.get(plane.location.shardIndex).slice(0, 2 * plane.expertBytes));
  const third = await f.cache.prepare(firstPlan, [0, 1]);
  assert.equal(third.gate.buffer, first.gate.buffer);
  assert.equal(third.up.buffer, first.up.buffer);
  assert.equal(third.down.dtype, 'q4_1');
  assert.equal(f.cache.getStats().workingBytes, firstPlan.bankBytes);
  assert(f.cache.getStats().peakAccountedGpuBytes <= f.policy.gpuBudgetBytes - f.policy.reserveBytes);
  await f.cache.destroy();
  assert(f.buffers.every(buffer => buffer.destroyed));
}

{
  const f = fixture(true, 256, true);
  const first = await f.cache.prepare(f.plan(0), [0]);
  const down = f.locations.get('blk.1.ffn_down_exps.weight');
  down.dtype = 'Q4_0'; down.size = ggufBlockSourceBytes(down.shape, down.dtype);
  const nextPlan = f.plan(1);
  f.policy.gpuBudgetBytes = f.policy.reserveBytes + nextPlan.bankBytes + nextPlan.expertBytes * f.policy.readConcurrency;
  const create = f.gpu.createBuffer;
  f.gpu.createBuffer = options => {
    if (options.label === 'routed_working_down') throw new Error('replacement allocation failed');
    return create(options);
  };
  await assert.rejects(f.cache.prepare(f.plan(1), [0]), /replacement allocation failed/);
  assert(!first.gate.buffer.destroyed && !first.up.buffer.destroyed, 'failed down replacement preserves owned unchanged planes');
  assert(first.down.buffer.destroyed);
  assert.equal(f.cache.getStats().workingBytes, first.gate.buffer.size + first.up.buffer.size);
  f.gpu.createBuffer = create;
  const recovered = await f.cache.prepare(f.plan(1), [0]);
  assert.equal(recovered.gate.buffer, first.gate.buffer);
  assert.equal(f.cache.getStats().workingBytes, f.plan(1).bankBytes);
  await f.cache.destroy();
  assert(f.buffers.every(buffer => buffer.destroyed));
}

{
  const f = fixture(true, 256, true);
  const first = await f.cache.prepare(f.plan(0), [0]);
  const down = f.locations.get('blk.1.ffn_down_exps.weight');
  down.dtype = 'Q4_0'; down.size = ggufBlockSourceBytes(down.shape, down.dtype);
  const plan = f.plan(1);
  const retained = await f.cache.prepare(plan, [0]);
  assert.equal(retained.down.buffer, first.down.buffer);
  f.policy.gpuBudgetBytes = f.policy.reserveBytes + plan.bankBytes + plan.expertBytes * f.policy.readConcurrency;
  const trimmed = await f.cache.prepare(plan, [1]);
  assert.notEqual(trimmed.down.buffer, first.down.buffer, 'unchanged signature still trims capacity under budget pressure');
  assert(first.down.buffer.destroyed);
  assert.equal(trimmed.gate.buffer, first.gate.buffer);
  assert.equal(trimmed.down.buffer.size, down.size);
  assert.equal(f.cache.getStats().workingBytes, plan.bankBytes);
  assert(f.cache.getStats().residentBytes <= f.policy.gpuBudgetBytes - f.policy.reserveBytes);
  for (const plane of plan.planes) assert.deepEqual(
    trimmed[plane.role].buffer.data.slice(plane.expertBytes, 2 * plane.expertBytes),
    f.shards.get(plane.location.shardIndex).slice(plane.expertBytes, 2 * plane.expertBytes));
  await f.cache.destroy();
  assert(f.buffers.every(buffer => buffer.destroyed));
}

// Caller-owned scratch is exclusive per reader, reused across layers, and never
// aliases host-retained chunks. Fake writeBuffer copies synchronously like WebGPU.
{
  const f = fixture(true, 256, true, true);
  for (const layer of [0, 1, 2, 0]) {
    const plan = f.plan(layer);
    const weights = await f.cache.prepare(plan, [0, 1, 2, 3], undefined, 'decode');
    for (const plane of plan.planes) assert.deepEqual(weights[plane.role].buffer.data,
      f.shards.get(plane.location.shardIndex));
  }
  assert.equal(f.destinations.size, f.policy.readConcurrency);
  assert.equal(f.cache.getStats().stagingAllocations, f.policy.readConcurrency);
  assert(f.cache.getStats().stagingReuses > 100);
  assert(f.cache.getStats().peakStagingBytes <= f.policy.stagingBytes);
  // A canceled read may partially write scratch; a subsequent complete read
  // must overwrite every byte before the upload becomes visible.
  f.setReadHook(async () => { throw new Error('source canceled'); });
  await assert.rejects(f.cache.prepare(f.plan(1), [0, 1], undefined, 'decode'), error => error.message === 'source canceled' || error.errors?.every(inner => inner.message === 'source canceled'));
  f.setReadHook(async () => {});
  const plan = f.plan(1), recovered = await f.cache.prepare(plan, [0, 1], undefined, 'decode');
  for (const plane of plan.planes) assert.deepEqual(recovered[plane.role].buffer.data.slice(0, 2 * plane.expertBytes),
    f.shards.get(plane.location.shardIndex).slice(0, 2 * plane.expertBytes));
  await f.cache.destroy();
}
{
  const f = fixture(true, 256, true, true);
  f.policy.hostCacheBytes = f.plan(0).expertBytes * 8;
  for (const layer of [0, 1, 2]) await f.cache.prepare(f.plan(layer), [0], undefined, 'decode');
  const reads = f.reads.length;
  const plan = f.plan(0), restored = await f.cache.prepare(plan, [0], undefined, 'decode');
  assert.equal(f.reads.length, reads);
  assert.equal(f.cache.getStats().stagingAllocations, 0);
  for (const plane of plan.planes) assert.deepEqual(restored[plane.role].buffer.data.slice(0, plane.expertBytes),
    f.shards.get(plane.location.shardIndex).slice(0, plane.expertBytes));
  await f.cache.destroy();
}

{
  const f = fixture(true, 256, true, true);
  f.locations.values().next().value.sourceTransform = { kind: 'litert_rowwise_dequant' };
  assert.throws(() => f.plan(0), /untransformed row-major supported packed storage/);
  await f.cache.destroy();
}

{
  const f = fixture(true, 256, true, true);
  const plan = f.plan(0);
  f.policy.storageMode = 'compact-decode';
  f.policy.cacheBytes = (plan.expertBytes * 2 + plan.numExperts * 4) * 3;
  const legacy = await f.cache.prepare(plan, [0], undefined, 'prefill');
  const first = await f.cache.prepare(plan, [0, 2], undefined, 'decode');
  assert(legacy.down.buffer.destroyed, 'phase transition retires legacy storage before compact allocations');
  assert.equal(first.numExperts, 2);
  assert.equal(first.sourceNumExperts, 4);
  let map = new Uint32Array(first.sourceExpertToSlot.data.buffer);
  assert.deepEqual([...map], [0, 0xffffffff, 1, 0xffffffff]);
  for (const plane of plan.planes) {
    for (const expert of [0, 2]) assert.deepEqual(
      first[plane.role].buffer.data.slice(map[expert] * plane.expertBytes, (map[expert] + 1) * plane.expertBytes),
      f.shards.get(plane.location.shardIndex).slice(expert * plane.expertBytes, (expert + 1) * plane.expertBytes));
    assert.equal(first[plane.role].shape[0], 2);
  }
  const before = f.cache.getStats();
  await f.cache.prepare(plan, [2, 0], undefined, 'decode');
  const hit = f.cache.getStats();
  assert.equal(hit.uploadBytes, before.uploadBytes, 'resident compact hits upload no expert payload');
  assert.equal(hit.sourceReadBytes, before.sourceReadBytes);
  assert.equal(hit.expertCopySubmissions, before.expertCopySubmissions, 'compact hits never copy to working banks');
  const replaced = await f.cache.prepare(plan, [2, 1], undefined, 'decode');
  map = new Uint32Array(replaced.sourceExpertToSlot.data.buffer);
  assert.equal(map[2], 1, 'selected hit stays pinned while another slot is evicted');
  assert.equal(map[1], 0);
  assert.equal(map[0], 0xffffffff);
  assert.equal(f.cache.getStats().workingBytes, 0);
  assert(f.cache.getStats().cacheBytes <= f.policy.cacheBytes);
  const again = await f.cache.prepare(plan, [0], undefined, 'prefill');
  assert(replaced.down.buffer.destroyed, 'return to prefill retires compact storage before legacy allocation');
  assert.equal(again.numExperts, 4);
  assert.equal(again.sourceExpertToSlot, undefined);
  await f.cache.destroy();
  assert(f.buffers.every(buffer => buffer.destroyed));
}
{
  const f = fixture(true, 256, true, true), plan = f.plan(0);
  f.policy.storageMode = 'compact-decode';
  f.policy.cacheBytes = (plan.expertBytes * 2 + plan.numExperts * 4) * 3;
  f.setReadHook(async () => { throw new Error('compact source failure'); });
  await assert.rejects(f.cache.prepare(plan, [0, 1], undefined, 'decode'), /compact source failure/);
  f.setReadHook(async () => {});
  const result = await f.cache.prepare(plan, [0, 1], undefined, 'decode');
  assert.deepEqual([...new Uint32Array(result.sourceExpertToSlot.data.buffer)].slice(0, 2).sort(), [0, 1]);
  await assert.rejects(f.cache.prepare(plan, [0, 1, 2], undefined, 'decode'), /slot capacity/);
  await f.cache.destroy();
  assert(f.buffers.every(buffer => buffer.destroyed));
}

{
  const f = fixture(true, 256, true), plan = f.plan(0);
  f.policy.storageMode = 'compact-decode';
  f.policy.cacheBytes = (plan.expertBytes * 2 + plan.numExperts * 4) * 3;
  const create = f.gpu.createBuffer;
  f.gpu.createBuffer = options => {
    if (options.label === 'compact_0_up') throw new Error('compact allocation failure');
    return create(options);
  };
  await assert.rejects(f.cache.prepare(plan, [0], undefined, 'decode'), /compact allocation failure/);
  assert(f.buffers.every(buffer => buffer.destroyed), 'partial compact arena allocation stays owned and is retired');
  assert.equal(f.cache.getStats().residentBytes, 0);
  f.gpu.createBuffer = create;
  const abort = new AbortController();
  f.setReadHook(async () => { abort.abort(new Error('compact cancelled')); });
  await assert.rejects(f.cache.prepare(plan, [0, 1], abort.signal, 'decode'), /compact cancelled/);
  f.setReadHook(async () => {});
  await f.cache.prepare(plan, [1, 0], undefined, 'decode');
  f.gpu.queue.onSubmittedWorkDone = async () => { throw new Error('lost queue'); };
  await assert.rejects(f.cache.destroy(), /cleanup failed/);
  assert(f.buffers.every(buffer => buffer.destroyed), 'queue failure still retires compact ownership');
  assert.equal(f.cache.getStats().residentBytes, 0);
}

for (const policy of ['lru', 'lfu']) {
  const f = fixture(false, 256, false, false, policy);
  for (const layer of [0, 1, 0, 1, 0, 2]) await f.cache.prepare(f.plan(layer), [0]);
  const before = f.cache.getStats().sourceReadBytes;
  for (const layer of [1, 0]) await f.cache.prepare(f.plan(layer), [0]);
  assert.equal(f.cache.getStats().sourceReadBytes - before, f.plan(0).expertBytes * (policy === 'lfu' ? 1 : 2));
  assert(f.cache.getStats().cacheBytes <= f.policy.cacheBytes);
  if (policy === 'lfu') {
    await assert.rejects(f.cache.prepare({ ...f.plan(0), layer: 3 }, [0]), /bounds/);
    await assert.rejects(f.cache.prepare({ ...f.plan(0), numExperts: 5 }, [0]), /bounds/);
    assert.equal(f.cache.getStats().frequencyHistoryEntries, 3);
  }
  f.policy.evictionPolicy = policy === 'lfu' ? 'lru' : 'lfu';
  await assert.rejects(f.cache.prepare(f.plan(0), [0]), /recreating/);
  await f.cache.destroy();
  assert.equal(f.cache.getStats().residentBytes, 0);
  assert.equal(f.cache.getStats().frequencyHistoryEntries, 0);
}
{
  const f = fixture(false, 256, false, false, 'lfu');
  // Working-bank hits count as use even without a payload lookup.
  for (const layer of [0, 0, 0, 1, 2, 0]) await f.cache.prepare(f.plan(layer), [0]);
  assert.equal(f.cache.getStats().cacheMisses, 3);
  await f.cache.destroy();
}

// Compact residency does not implement LFU; never silently ignore the policy.
{
  const f = fixture(false, 256, true, false, 'lfu');
  assert.equal(validateQwen35RoutedConfig(f.policy), f.policy, 'payload-copy retains LFU');
  f.policy.storageMode = 'compact-decode';
  assert.throws(() => validateQwen35RoutedConfig(f.policy), /requires evictionPolicy=lru/);
  const plan = planRoutedExpertBank(f.manifest, f.locations, 0);
  await assert.rejects(f.cache.prepare(plan, [0], undefined, 'decode'), /requires evictionPolicy=lru/);
  assert.equal(f.buffers.length, 0, 'unsupported policy fails before GPU allocation');
  await f.cache.destroy();
}

// Synthetic lifecycle evidence only: explicit quotas conserve total bytes.
{
  const f = fixture(true, 256, true, true), plan = f.plan(0);
  f.policy.storageMode = 'compact-decode';
  const bytes = slots => slots * plan.expertBytes + plan.numExperts * 4;
  f.policy.cacheBytes = bytes(2) * 3;
  f.policy.compactLayerBytes = { 0: bytes(3), 1: bytes(2), 2: bytes(1) };
  validateQwen35RoutedConfig(f.policy);
  for (let layer = 0; layer < 3; layer++) {
    const weights = await f.cache.prepare(f.plan(layer), [0], undefined, 'decode');
    assert.equal(weights.numExperts, 3 - layer);
  }
  await f.cache.prepare(plan, [1, 2], undefined, 'decode');
  const before = f.cache.getStats();
  await f.cache.prepare(plan, [2, 0, 1], undefined, 'decode');
  const after = f.cache.getStats();
  assert.equal(after.compactLayers[0].cacheHits - before.compactLayers[0].cacheHits, 3);
  assert.equal(after.compactLayers[0].sourceReadBytes, before.compactLayers[0].sourceReadBytes);
  assert.equal(after.compactLayers[0].evictions, 0);
  assert.equal(after.compactLayers[0].uploadBytes, plan.expertBytes * 3);
  assert.equal(after.cacheBytes, f.policy.cacheBytes);
  assert.equal(after.compactLayers[2].cacheMisses, 1);
  assert.throws(() => validateQwen35RoutedConfig({ ...f.policy, compactLayerBytes: { 0: bytes(7) } }), /exceeds/);
  assert.throws(() => validateQwen35RoutedConfig({ ...f.policy, compactLayerBytes: { 0: 5 } }), /aligned/);
  assert.throws(() => validateQwen35RoutedConfig({ ...f.policy, storageMode: 'payload-copy' }), /compact-decode/);
  assert.throws(() => validateQwen35RoutedConfig({ ...f.policy, compactLayerBytes: [4, 4, 4] }), /aligned/);
  await f.cache.destroy();
  assert(f.buffers.every(buffer => buffer.destroyed));
}
{
  const f = fixture(true, 256, true, true), plan = f.plan(0);
  f.policy.storageMode = 'compact-decode';
  f.policy.compactLayerBytes = { 0: f.policy.cacheBytes };
  await assert.rejects(f.cache.prepare(plan, [0], undefined, 'decode'), /every assigned routed layer/);
  assert.equal(f.buffers.length, 0, 'incomplete quotas fail before allocation');
  await f.cache.destroy();
}

{
  const f = fixture(true, 256, true, true), plan = f.plan(0);
  f.policy.storageMode = 'compact-decode';
  f.policy.compactPrefillBytes = plan.bankBytes + plan.expertBytes * f.policy.readConcurrency;
  f.policy.cacheBytes = f.policy.compactPrefillBytes + (plan.expertBytes * 2 + plan.numExperts * 4) * 3;
  const resident = await f.cache.prepare(plan, [0, 1], undefined, 'decode');
  assert.equal(resident.numExperts, 2, 'prefill reservation is subtracted before slot allocation');
  const prefill = await f.cache.prepare(plan, [2, 3], undefined, 'prefill');
  assert(!resident.down.buffer.destroyed, 'prefill keeps the separately owned compact slots alive');
  assert(f.cache.getStats().residentBytes <= f.policy.cacheBytes, 'compact and transient storage share one budget');
  const before = f.cache.getStats();
  const reused = await f.cache.prepare(plan, [1, 0], undefined, 'decode');
  const after = f.cache.getStats();
  assert.equal(reused.down.buffer, resident.down.buffer);
  assert(prefill.down.buffer.destroyed, 'decode retires only transient prefill storage');
  assert.equal(after.sourceReadBytes, before.sourceReadBytes, 'retained decode hits do not reread experts');
  assert.equal(after.uploadBytes, before.uploadBytes);
  f.setReadHook(async () => { throw new Error('persistent prefill source failure'); });
  await assert.rejects(f.cache.prepare(plan, [2], undefined, 'prefill'), /persistent prefill source failure/);
  assert(!resident.down.buffer.destroyed, 'prefill failure preserves independent immutable compact weights');
  f.setReadHook(async () => {});
  const recovered = await f.cache.prepare(plan, [0], undefined, 'decode');
  assert.equal(recovered.down.buffer, resident.down.buffer);
  await f.cache.destroy();
  assert(f.buffers.every(buffer => buffer.destroyed), 'both storage owners retire on unload');
}
{
  const f = fixture(true, 256, true, true), plan = f.plan(0);
  f.policy.storageMode = 'compact-decode';
  f.policy.compactPrefillBytes = plan.bankBytes;
  f.policy.cacheBytes += f.policy.compactPrefillBytes;
  await assert.rejects(f.cache.prepare(plan, [0], undefined, 'prefill'), /reservation cannot hold/);
  assert.equal(f.buffers.length, 0);
  assert.throws(() => validateQwen35RoutedConfig({ ...f.policy, compactPrefillBytes: f.policy.cacheBytes }), /reservation/);
  await f.cache.destroy();
}

{
  const f = fixture(true, 256, true, true), plan = f.plan(0);
  f.policy.storageMode = 'compact-decode';
  f.policy.cacheBytes = (plan.expertBytes * 2 + plan.numExperts * 4) * 3;
  const weights = await f.cache.prepare(plan, [0, 1], undefined, 'decode');
  assert.equal(f.destinations.size, 2, 'each concurrent reader reuses one immutable-until-upload staging allocation');
  assert.equal(f.cache.getStats().stagingAllocations, 2);
  assert(f.cache.getStats().stagingReuses > 2);
  assert(f.cache.getStats().peakStagingBytes <= f.policy.stagingBytes);
  for (const plane of plan.planes) {
    assert.deepEqual(weights[plane.role].buffer.data.slice(0, plane.expertBytes * 2),
      f.shards.get(plane.location.shardIndex).slice(0, plane.expertBytes * 2));
  }
  const abort = new AbortController();
  f.setReadHook(async () => { abort.abort(new Error('cancel compact staging')); });
  await assert.rejects(f.cache.prepare(plan, [2, 3], abort.signal, 'decode'), /cancel compact staging/);
  f.setReadHook(async () => {});
  const recovered = await f.cache.prepare(plan, [2, 3], undefined, 'decode');
  for (const plane of plan.planes) {
    const uploaded = recovered[plane.role].buffer.data;
    const expected = f.shards.get(plane.location.shardIndex);
    const map = new Uint32Array(recovered.sourceExpertToSlot.data.buffer);
    for (const expert of [2, 3]) {
      assert.deepEqual(uploaded.slice(map[expert] * plane.expertBytes, (map[expert] + 1) * plane.expertBytes),
        expected.slice(expert * plane.expertBytes, (expert + 1) * plane.expertBytes));
    }
  }
  assert(f.cache.getStats().peakStagingBytes <= f.policy.stagingBytes, 'cancelled readers release staging before retry');
  await f.cache.destroy();
}

// Residency budgets belong to loaded stages, not absent layers on other peers.
{
  const stage = { layers: new Map([[44, {}], [45, {}], [46, {}], [47, {}]]) };
  assert.equal(getRoutedExpertLayerCount(stage, 44, 48), 4);
  assert.equal(getRoutedExpertLayerCount({ layers: new Map(Array.from({ length: 48 }, (_, i) => [i, {}])) }, 0, 48), 48);
  assert.throws(() => getRoutedExpertLayerCount(stage, 43, 48), /loaded partition/);
  assert.throws(() => getRoutedExpertLayerCount({ layers: new Map() }, 44, 48), /loaded partition/);
  assert.throws(() => getRoutedExpertLayerCount({ layers: new Map([[48, {}]]) }, 48, 48), /loaded partition/);
}

{
  const f = fixture(), plan = f.plan(2);
  const policy = { ...f.policy, storageMode: 'compact-decode', compactPrefillBytes: 0, compactPrefillReuse: 'none', prefillCompactAdmission: 'none', sourceReadMode: 'plane-serial', prefillUploadMode: 'expert-copy',
    compactLayerBytes: null, cacheBytes: 3 * (plan.expertBytes + plan.numExperts * 4) };
  const whole = { layers: new Map([[0, {}], [1, {}], [2, {}]]) };
  const stage = { layers: new Map([[2, {}]]) };
  const capacity = loader => compactExpertCapacity(plan, { device: f.gpu, policy,
    compactLayerCount: getRoutedExpertLayerCount(loader, 2, plan.numLayers) });
  assert.equal(capacity(whole), 1);
  assert.equal(capacity(stage), 3);
  policy.compactLayerBytes = { 2: policy.cacheBytes };
  assert.equal(capacity(stage), 3, 'assigned-layer quotas preserve original indices');
  await f.cache.destroy();
}

// Skipped host admission still reuses scratch without aliasing retained payloads.
{
  const f = fixture(false, 256, false, true), plan = f.plan(0);
  f.policy.hostCacheBytes = plan.expertBytes * 6;
  f.policy.hostCacheAdmissionPhase = 'decode';
  await f.cache.prepare(plan, [0, 1], undefined, 'prefill');
  assert.equal(f.cache.getStats().hostCacheBytes, 0);
  assert(f.cache.getStats().stagingReuses > 0);
  assert(f.destinations.size <= f.policy.readConcurrency);
  await f.cache.prepare(plan, [2], undefined, 'decode');
  assert(f.cache.getStats().hostCacheBytes > 0);
  await f.cache.prepare(f.plan(1), [0, 1], undefined, 'prefill');
  const reads = f.reads.length;
  const restored = await f.cache.prepare(plan, [2], undefined, 'decode');
  assert.equal(f.reads.length, reads, 'retained payload survives intervening scratch reuse');
  for (const plane of plan.planes) {
    assert.deepEqual(restored[plane.role].buffer.data.slice(2 * plane.expertBytes, 3 * plane.expertBytes),
      f.shards.get(plane.location.shardIndex).slice(2 * plane.expertBytes, 3 * plane.expertBytes));
  }
  assert(f.cache.getStats().peakStagingBytes <= f.policy.stagingBytes);
  await f.cache.destroy();
  assert.equal(f.cache.getStats().hostCacheBytes, 0);
}

// Newly allocated cache/working buffers are explicitly cleared once before writeBuffer,
// while evicted replacement buffers reuse without extra clears.
{
  const f = fixture(), plan0 = f.plan(0), plan1 = f.plan(1);
  const ops = [];
  const baseEncoder = f.gpu.createCommandEncoder.bind(f.gpu);
  const baseWrite = f.gpu.queue.writeBuffer.bind(f.gpu.queue);
  const trackedGpu = {
    limits: f.gpu.limits,
    createBuffer(desc) {
      const buf = f.gpu.createBuffer(desc);
      buf.label = desc.label;
      return buf;
    },
    createCommandEncoder() {
      const enc = baseEncoder();
      const commands = [];
      return {
        clearBuffer(buf) {
          commands.push(() => ops.push({ op: 'clear', buf, label: buf.label }));
        },
        copyBufferToBuffer(from, start, to, end, bytes) {
          const inner = enc;
          inner.copyBufferToBuffer(from, start, to, end, bytes);
        },
        finish() {
          const innerCmds = enc.finish();
          return [...commands, ...innerCmds];
        },
      };
    },
    queue: {
      onSubmittedWorkDone: f.gpu.queue.onSubmittedWorkDone,
      writeBuffer(buffer, offset, bytes) {
        ops.push({ op: 'write', buf: buffer, label: buffer.label });
        return baseWrite(buffer, offset, bytes);
      },
      submit(batch) {
        return f.gpu.queue.submit(batch);
      },
    },
  };
  const policy = { ...f.policy, cacheBytes: plan0.expertBytes, readConcurrency: 1 };
  const cache = new RoutedExpertCache({
    device: trackedGpu, policy, compactLayerCount: 3, numLayers: 3, numExperts: 4, otherGpuBytes: () => 0,
    readRange: async (shard, offset, bytes) => f.shards.get(shard).slice(offset, offset + bytes).buffer,
  });
  await cache.prepare(plan0, [0]);
  const initialEntryBufs = [...new Set(ops.filter(e => e.op === 'write').map(e => e.buf))];
  assert.equal(initialEntryBufs.length, 1);
  const entryBuf = initialEntryBufs[0];
  const entryClearIdx = ops.findIndex(e => e.op === 'clear' && e.buf === entryBuf);
  const entryFirstWriteIdx = ops.findIndex(e => e.op === 'write' && e.buf === entryBuf);
  assert(entryClearIdx >= 0 && entryFirstWriteIdx > entryClearIdx,
    'newly allocated entry buffer must be cleared before first writeBuffer');
  for (const role of ['gateUp', 'down']) {
    const workClears = ops.filter(e => e.op === 'clear' && e.label === `routed_working_${role}`);
    assert.equal(workClears.length, 1, `working bank ${role} should be cleared once on allocation`);
  }
  const opCountBeforeReuse = ops.length;
  await cache.prepare(plan1, [0]);
  assert.equal(cache.getStats().bufferReuses, 1);
  const reuseOps = ops.slice(opCountBeforeReuse);
  assert.equal(reuseOps.filter(e => e.op === 'clear').length, 0,
    'evicted replacement buffer reuse should not trigger an extra clear');
  assert(reuseOps.some(e => e.op === 'write' && e.buf === entryBuf),
    'reused replacement entry buffer should receive writeBuffer for Layer 1');
  await cache.destroy();
}
