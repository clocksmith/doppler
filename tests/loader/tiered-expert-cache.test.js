import assert from 'node:assert/strict';
import test from 'node:test';
import { TieredExpertCache } from '../../src/loader/experts/tiered-expert-cache.js';
import { DEFAULT_EXPERT_CACHE_CONFIG } from '../../src/config/schema/runtime/loading.schema.js';
import { markDeviceLost } from '../../src/memory/device-residency.js';

globalThis.GPUBufferUsage = { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8, MAP_WRITE: 2 };
globalThis.GPUMapMode = { WRITE: 2 };
const turn = () => new Promise(resolve => setImmediate(resolve));
function fixture(change = {}) {
  const policy = { ...structuredClone(DEFAULT_EXPERT_CACHE_CONFIG.qwen35Routed), enabled: true,
    storageMode: 'tiered-compact', tiered: { residentLayers: [0], parkedLayers: [1], mappedCacheBytes: 96, mappedProtectedShare: 0 },
    sourceReadMode: 'expert-lease-batch', cacheBytes: 416, compactLayerBytes: { 1: 64, 2: 64 },
    stagingBytes: 256, readConcurrency: 2, gpuBudgetBytes: 1024, reserveBytes: 128, ...change };
  const source = Uint8Array.from({ length: 288 }, (_, i) => i % 251);
  const plans = Array.from({ length: 3 }, (_, layer) => ({ layer, numLayers: 3, numExperts: 4,
    hiddenSize: 1, intermediateSize: 2, expertBytes: 24, bankBytes: 96,
    planes: ['gate', 'up', 'down'].map((role, i) => ({ role, dtype: 'f32', name: `${layer}_${role}`,
      expertBytes: 8, bytes: 32, location: { shardIndex: 0, offset: layer * 96 + i * 32, size: 32, shape: [4, 2, 1] } })) }));
  const state = { live: 0, reads: 0, leases: 0, failRead: false, failDispose: false, waitRead: null,
    encoders: 0, submitted: 0, fences: 0, writes: 0, activeReads: 0, peakReads: 0, failFence: false, fence: Promise.resolve() };
  const device = { limits: { maxBufferSize: 1024, maxStorageBufferBindingSize: 1024 },
    lost: new Promise(() => {}),
    createBuffer(descriptor) {
      state.live += descriptor.size;
      return { ...descriptor, data: new Uint8Array(descriptor.size), destroyed: false,
        mapped: descriptor.mappedAtCreation === true,
        getMappedRange() { assert(this.mapped); return this.data.buffer; },
        async mapAsync(mode) { assert.equal(mode, GPUMapMode.WRITE); assert(!this.destroyed && !this.mapped); this.mapped = true; },
      unmap() { this.data = new Uint8Array(structuredClone(this.data.buffer, { transfer: [this.data.buffer] })); this.mapped = false; },
        destroy() {
          if (state.failDispose) throw Error('dispose failed');
          if (!this.destroyed) state.live -= this.size;
          this.destroyed = true;
        } };
    },
    createCommandEncoder() {
      state.encoders++;
      const ops = [];
      return { copyBufferToBuffer(source, from, target, to, bytes) {
        ops.push(() => { assert(!source.destroyed && !source.mapped); target.data.set(source.data.subarray(from, from + bytes), to); });
      }, finish: () => ops };
    },
    queue: { writeBuffer(target, offset, data) {
      state.writes++;
      target.data.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), offset);
    }, submit(commands) { state.submitted++; for (const ops of commands) for (const op of ops) op(); },
    onSubmittedWorkDone() { state.fences++; return state.failFence ? Promise.reject(Error('fence failed')) : state.fence; } } };
  const options = { device, policy, otherGpuBytes: () => 0,
    readRange: async () => { throw Error('Unowned fallback must not run'); },
    rangeLease: { maxPartBytes: 24, memoryBytes: 80, concurrency: 2,
      read: async () => { throw Error('Whole expert batches required'); },
      async readMany(parts) {
        state.reads++; state.activeReads++; state.peakReads = Math.max(state.peakReads, state.activeReads);
        try {
          await state.waitRead;
          if (state.failRead) throw Error('source authentication failed');
          const bytes = new Uint8Array(parts.reduce((sum, row) => sum + row.length, 0));
          let offset = 0;
          for (const part of parts) { bytes.set(source.subarray(part.offset, part.offset + part.length), offset); offset += part.length; }
          state.leases++;
          return { bytes, release() { state.leases--; structuredClone(bytes.buffer, { transfer: [bytes.buffer] }); } };
        } finally { state.activeReads--; }
      } } };
  const cache = new TieredExpertCache(options, plans, 2);
  const verify = (weights, layer, expert) => {
    const slot = weights.sourceExpertToSlot ? new Uint32Array(weights.sourceExpertToSlot.data.buffer)[expert] : expert;
    for (const [i, role] of ['gate', 'up', 'down'].entries()) assert.deepEqual(
      weights[role].buffer.data.slice(slot * 8, slot * 8 + 8), source.slice(layer * 96 + i * 32 + expert * 8, layer * 96 + i * 32 + expert * 8 + 8));
  };
  return { cache, state, plans, options, verify };
}

test('resident setup and parked/T1 stream copies preserve source expert identity in both phases', async () => {
  const { cache, state, plans, verify } = fixture();
  assert.equal(cache.getResidentWeights(0), null);
  await assert.rejects(cache.prepare(plans[2], [0, 1], undefined, 'prefill'), /completed setup/);
  await cache.preload();
  assert.equal(state.reads, 8);
  assert.equal(state.leases, 0);
  assert.equal(state.peakReads, 2);
  for (const expert of [0, 3]) verify(cache.getResidentWeights(0), 0, expert);
  assert.equal(cache.getResidentWeights(0).sourceExpertToSlot, undefined, 'resident kernels use original IDs without a CPU cut');
  const parked = await cache.prepare(plans[1], [3, 1], undefined, 'prefill');
  verify(parked, 1, 3); verify(parked, 1, 1);
  assert.equal(state.reads, 8, 'parked full banks are read once in setup');
  const streamed = await cache.prepare(plans[2], [0, 1], undefined, 'prefill');
  verify(streamed, 2, 0); verify(streamed, 2, 1);
  await cache.prepare(plans[2], [2, 3], undefined, 'decode');
  const fresh = await cache.prepare(plans[2], [0, 1], undefined, 'decode');
  verify(fresh, 2, 0); verify(fresh, 2, 1);
  assert.equal(state.reads, 12, 'T1 hits refill evicted GPU slots without another authenticated source acquisition');
  assert.equal(state.leases, 0);
  assert.equal(cache.getStats().tiered.mapped.pinnedBytes, 96);
  assert(cache.getStats().residentBytes <= 416);
  assert(cache.getStats().peakStagingBytes <= 256);
  assert.equal(cache.capacity(2), 2);
  assert.equal(cache.capacity(0), 4);
  assert.equal(cache.capacity(99), null);
  await assert.rejects(cache.prepare({ ...plans[2] }, [0], undefined, 'decode'), /admitted source plan/);
  await cache.destroy();
  assert.equal(state.live, 0);
  assert.equal(cache.getStats().residentBytes, 0);
});

test('cancelled and rejected streamed reads settle leases before reuse and retryable unload', async () => {
  const { cache, state, plans } = fixture();
  await cache.preload();
  state.failRead = true;
  await assert.rejects(cache.prepare(plans[2], [0, 1], undefined, 'decode'), /authentication/);
  assert.equal(state.activeReads, 0);
  assert.equal(state.leases, 0);
  state.failRead = false;
  let release;
  state.waitRead = new Promise(resolve => { release = resolve; });
  const abort = new AbortController();
  const active = cache.prepare(plans[2], [0, 1], abort.signal, 'prefill');
  await turn(); abort.abort(); release();
  await assert.rejects(active, /abort/i);
  assert.equal(state.leases, 0);
  state.waitRead = null;
  await cache.prepare(plans[2], [0, 1], undefined, 'decode');
  state.failDispose = true;
  await assert.rejects(cache.destroy(), /cleanup failed/);
  assert(state.live > 0);
  state.failDispose = false;
  await cache.destroy();
  assert.equal(state.live, 0);
});

test('close cancels setup and waits cancellation-ignoring source reads before releasing allocations', async () => {
  const { cache, state } = fixture();
  let release;
  state.waitRead = new Promise(resolve => { release = resolve; });
  const loading = cache.preload();
  await turn();
  let closed = false;
  const closing = cache.destroy().then(() => { closed = true; });
  await turn(); assert.equal(closed, false);
  release();
  await assert.rejects(loading, /unloaded/);
  await closing;
  assert.equal(state.live, 0);
  assert.equal(state.leases, 0);
  assert.equal(cache.getResidentWeights(0), null);
});

test('all-resident placement rejects invalid lease lanes before allocating or publishing empty banks', async () => {
  const { cache, state, plans, options } = fixture();
  const policy = { ...options.policy, compactLayerBytes: null,
    tiered: { residentLayers: [0, 1, 2], parkedLayers: [], mappedCacheBytes: 0, mappedProtectedShare: 0 } };
  for (const change of [{ concurrency: 0 }, { concurrency: 1.5 }, { maxPartBytes: Infinity },
    { maxPartBytes: 25 }, { memoryBytes: 4 }]) {
    assert.throws(() => new TieredExpertCache({ ...options, policy,
      rangeLease: { ...options.rangeLease, ...change } }, plans, 2), /stagingBytes/);
    assert.equal(state.live, 0);
    assert.equal(state.reads, 0);
  }
  await cache.destroy();
});

test('ordinary failed fences retain ownership, while confirmed device loss permits complete retirement', async () => {
  const { cache, state, plans, options } = fixture();
  await cache.preload();
  await cache.prepare(plans[2], [0, 1], undefined, 'decode');
  state.failFence = true;
  await assert.rejects(cache.destroy(), /cleanup failed/);
  assert(state.live > 0, 'an ordinary rejected fence cannot release still-owned resident banks');
  markDeviceLost(options.device);
  await cache.destroy();
  assert.equal(state.live, 0);
  assert.equal(cache.getStats().residentBytes, 0);
  assert.equal(cache.getResidentWeights(0), null);
});

test('resident setup bounds queued upload payloads by retaining every lane until its actual fence', async () => {
  const { cache, state } = fixture();
  let complete;
  state.fence = new Promise(resolve => { complete = resolve; });
  const loading = cache.preload();
  await turn();
  assert.equal(state.reads, 2, 'no lane reads another expert while its native upload is outstanding');
  assert.equal(state.leases, 2, 'leases stay charged through the bounded upload drain');
  assert.equal(cache.getStats().peakStagingBytes, 128, '80-byte reader reservation plus two24-byte upload payloads');
  assert.equal(cache.getResidentWeights(0), null);
  complete(); await loading;
  assert.equal(state.leases, 0);
  await cache.destroy();
  assert.equal(state.live, 0);
});


test('mapped admission phase is explicit while parked setup remains complete', async () => {
  const { cache, plans } = fixture({ hostCacheAdmissionPhase: 'decode' });
  await cache.preload();
  await cache.prepare(plans[2], [0, 1], undefined, 'prefill');
  assert.equal(cache.getStats().tiered.mapped.evictableBytes, 0);
  assert.equal(cache.getStats().tiered.mapped.pinnedBytes, 96);
  await cache.prepare(plans[2], [2, 3], undefined, 'decode');
  assert.equal(cache.getStats().tiered.mapped.evictableBytes, 48);
  await cache.destroy();
});

test('all-resident expert-parallel setup preloads direct slab banks without rangeLease', async () => {
  const { cache: unused, plans, options, verify } = fixture();
  await unused.destroy();
  const source = Uint8Array.from({ length: 288 }, (_, i) => i % 251);
  let directReads = 0;
  const parallelPolicy = {
    ...options.policy,
    sourceReadMode: 'expert-parallel',
    cacheBytes: 288,
    compactLayerBytes: null,
    stagingBytes: 192,
    readConcurrency: 2,
    tiered: { residentLayers: [0, 1, 2], parkedLayers: [], mappedCacheBytes: 0, mappedProtectedShare: 0 },
  };
  const parallelCache = new TieredExpertCache({
    ...options,
    policy: parallelPolicy,
    rangeLease: null,
    async readRangeInto(_shard, start, destination) {
      directReads++;
      destination.set(source.subarray(start, start + destination.byteLength));
      return destination.byteLength;
    },
  }, plans, 2);
  await parallelCache.preload();
  assert.equal(directReads, 36);
  for (const layer of [0, 1, 2]) {
    const res = parallelCache.getResidentWeights(layer);
    assert.ok(res);
    for (const expert of [0, 1, 2, 3]) verify(res, layer, expert);
  }
  assert(parallelCache.getStats().peakStagingBytes <= 192);
  await parallelCache.destroy();
});

test('mixed host-cached hits submit GPU copies before pending storage misses resolve (storage-aware overlap)', async () => {
  // readConcurrency: 1 ensures a cold SSD miss placed before a host-cache hit would block the hit if mixed in one queue.
  const { cache, state, plans, verify } = fixture({ readConcurrency: 1, hostCacheAdmissionPhase: 'decode' });
  await cache.preload();
  // Admit expert 3 into host L2 during decode, then evict it from GPU L1 during prefill (experts 0, 1 stay off host L2).
  await cache.prepare(plans[2], [3], undefined, 'decode');
  await cache.prepare(plans[2], [0, 1], undefined, 'prefill');
  const readsBefore = state.reads;
  const submittedBefore = state.submitted;
  const mappedMissesBefore = cache.getStats().tiered.mapped.misses;
  const mappedHitsBefore = cache.getStats().tiered.mapped.hits;

  let releaseRead;
  state.waitRead = new Promise(resolve => { releaseRead = resolve; });
  // Expert 2 is a storage miss placed BEFORE expert 3 (host-cache hit).
  const active = cache.prepare(plans[2], [2, 3], undefined, 'decode');
  await turn();
  assert.equal(state.activeReads, 1, 'storage miss read is in flight');
  assert.equal(state.submitted, submittedBefore + 1, 'host-cached hit must submit its GPU copy before the storage read completes');

  releaseRead();
  const weights = await active;
  verify(weights, 2, 2);
  verify(weights, 2, 3);
  assert.equal(state.reads, readsBefore + 1, 'only the true storage miss reads from storage');
  assert.equal(state.leases, 0);
  // Ensure host cache misses are counted once per true storage miss (never double-probed).
  assert.equal(cache.getStats().tiered.mapped.misses, mappedMissesBefore + 1);
  // Expert 3 hit upfront + expert 2 copied from mapped cache after admission.
  assert.equal(cache.getStats().tiered.mapped.hits, mappedHitsBefore + 2);
  await cache.destroy();
  assert.equal(state.live, 0);
});

test('cancellation during mixed host-hit and storage-miss preparation drains copies, rolls back slots, and recovers', async () => {
  const { cache, state, plans, verify } = fixture({ readConcurrency: 1, hostCacheAdmissionPhase: 'decode' });
  await cache.preload();
  await cache.prepare(plans[2], [3], undefined, 'decode');
  await cache.prepare(plans[2], [0, 1], undefined, 'prefill');
  const submittedBefore = state.submitted;

  let releaseRead;
  state.waitRead = new Promise(resolve => { releaseRead = resolve; });
  const abort = new AbortController();
  const active = cache.prepare(plans[2], [2, 3], abort.signal, 'decode');
  await turn();
  assert.equal(state.activeReads, 1);
  assert.equal(state.submitted, submittedBefore + 1, 'host-hit copy already submitted before abort');

  abort.abort();
  releaseRead();
  await assert.rejects(active, /abort/i);
  assert.equal(state.activeReads, 0);
  assert.equal(state.leases, 0);
  assert.equal(cache.getStats().tiered.mapped.pendingCopies, 0);

  state.waitRead = null;
  const recovered = await cache.prepare(plans[2], [2, 3], undefined, 'decode');
  verify(recovered, 2, 2);
  verify(recovered, 2, 3);
  await cache.destroy();
  assert.equal(state.live, 0);
});

test('batch sizing divides only true storage misses across admitted lanes after draining host hits', async () => {
  // 6 experts on layer 2 (map 24 + 3*24 = 96 -> capacity 3); two lanes with maxPartBytes=48 (up to 2 experts/batch).
  // Requesting [ssdMiss(0), ssdMiss(1), hostHit(3)]: sizing batchSize over all 3 misses gives batchSize=2,
  // serializing [0, 1] into one 6-part read on one lane; draining hostHit(3) upfront leaves 2 true storage
  // misses so batchSize=1 and both lanes start their 3-part reads concurrently.
  const policy = {
    ...structuredClone(DEFAULT_EXPERT_CACHE_CONFIG.qwen35Routed),
    enabled: true,
    storageMode: 'tiered-compact',
    tiered: { residentLayers: [], parkedLayers: [], mappedCacheBytes: 96, mappedProtectedShare: 0 },
    sourceReadMode: 'expert-lease-batch',
    expertBatchSize: 2,
    hostCacheAdmissionPhase: 'decode',
    cacheBytes: 192,
    compactLayerBytes: { 0: 96 },
    stagingBytes: 320,
    readConcurrency: 2,
    gpuBudgetBytes: 1024,
    reserveBytes: 128,
  };
  const source = Uint8Array.from({ length: 144 }, (_, i) => (i + 7) % 251);
  const plan = {
    layer: 0, numLayers: 1, numExperts: 6, hiddenSize: 1, intermediateSize: 2, expertBytes: 24, bankBytes: 144,
    planes: ['gate', 'up', 'down'].map((role, i) => ({
      role, dtype: 'f32', name: `0_${role}`, expertBytes: 8, bytes: 48,
      location: { shardIndex: 0, offset: i * 48, size: 48, shape: [6, 2, 1] },
    })),
  };
  const { options: baseOptions } = fixture();
  let tracking = false;
  let startedCalls = 0;
  const partCounts = [];
  let releaseBoth;
  const bothStarted = new Promise(resolve => { releaseBoth = resolve; });
  const rangeLease = {
    maxPartBytes: 48,
    maxRanges: 6,
    memoryBytes: 128,
    concurrency: 2,
    read: async () => { throw Error('Whole expert batches required'); },
    async readMany(parts) {
      if (tracking) {
        partCounts.push(parts.length);
        startedCalls++;
        if (startedCalls === 2) releaseBoth();
        await Promise.race([bothStarted, new Promise((_, reject) => setTimeout(() => reject(Error('storage misses did not start concurrently on 2 lanes')), 300))]);
      }
      const bytes = new Uint8Array(parts.reduce((sum, row) => sum + row.length, 0));
      let offset = 0;
      for (const part of parts) { bytes.set(source.subarray(part.offset, part.offset + part.length), offset); offset += part.length; }
      return { bytes, release() { structuredClone(bytes.buffer, { transfer: [bytes.buffer] }); } };
    },
  };
  const batchCache = new TieredExpertCache({ ...baseOptions, policy, rangeLease }, [plan], 3);
  await batchCache.preload();
  // Admit expert 3 into host L2 during decode, then fill GPU L1 with [2, 4, 5] in prefill (evicting 3 from GPU L1; 0 and 1 stay cold).
  await batchCache.prepare(plan, [3], undefined, 'decode');
  await batchCache.prepare(plan, [2, 4, 5], undefined, 'prefill');

  tracking = true;
  const weights = await batchCache.prepare(plan, [0, 1, 3], undefined, 'decode');
  assert.deepEqual(partCounts, [3, 3], 'two true storage misses must split across both lanes (3 parts each), not batch into [6]');
  const slotMap = new Uint32Array(weights.sourceExpertToSlot.data.buffer);
  for (const expert of [0, 1, 3]) {
    const slot = slotMap[expert];
    for (const [i, role] of ['gate', 'up', 'down'].entries()) {
      assert.deepEqual(weights[role].buffer.data.slice(slot * 8, slot * 8 + 8), source.slice(i * 48 + expert * 8, i * 48 + expert * 8 + 8));
    }
  }
  await batchCache.destroy();
});

test('prepare batches multiple mapped-L2 hits into one encoder, one submit, and one shared fence ahead of storage misses', async () => {
  const { cache, state, plans, verify } = fixture({ readConcurrency: 2 });
  await cache.preload();
  // Layer 1 is parked (all 4 experts in mapped L2), compact capacity = 2.
  const encodersBefore = state.encoders;
  const submittedBefore = state.submitted;
  const fencesBefore = state.fences;
  const readsBefore = state.reads;
  const weights = await cache.prepare(plans[1], [3, 1], undefined, 'decode');
  verify(weights, 1, 3);
  verify(weights, 1, 1);
  assert.equal(state.reads, readsBefore, 'parked hits perform zero storage reads');
  assert.equal(state.encoders - encodersBefore, 1, 'two parked L2 hits share one command encoder');
  assert.equal(state.submitted - submittedBefore, 1, 'two parked L2 hits share one queue.submit');
  assert.equal(state.fences - fencesBefore, 1, 'two parked L2 hits share one onSubmittedWorkDone fence');
  const stats = cache.getStats();
  assert.equal(stats.expertCopySubmissions, 1);
  assert.equal(stats.hitBatchSubmissions, 1);
  assert.equal(stats.batchedHitExperts, 2);
  assert.equal(stats.tiered.mapped.hits, 2);
  assert.equal(stats.tiered.mapped.misses, 0);
  assert.equal(stats.tiered.mapped.copySubmissions, 1);
  await cache.destroy();
  assert.equal(state.live, 0);
});
