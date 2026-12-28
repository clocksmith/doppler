import assert from 'node:assert/strict';
import test from 'node:test';
import { CompactExpertCache } from '../../src/loader/experts/compact-expert-cache.js';
import { createRoutedExpertCounters } from '../../src/loader/experts/routed-expert-source.js';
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

function stagingFixture(policyChange = {}, leaseChange = {}, otherGpuBytes = () => 0) {
  const source = Uint8Array.from({ length: 288 }, (_, i) => (i * 7 + 13) % 251);
  const plans = Array.from({ length: 3 }, (_, layer) => ({
    layer, numLayers: 3, numExperts: 4, hiddenSize: 1, intermediateSize: 2, expertBytes: 24, bankBytes: 96,
    planes: ['gate', 'up', 'down'].map((role, i) => ({
      role, dtype: 'f32', name: `${layer}_${role}`, expertBytes: 8, bytes: 32,
      location: { shardIndex: 0, offset: layer * 96 + i * 32, size: 32, shape: [4, 2, 1] },
    })),
  }));
  const policy = {
    ...structuredClone(DEFAULT_EXPERT_CACHE_CONFIG.qwen35Routed),
    enabled: true,
    storageMode: 'tiered-compact',
    tiered: { residentLayers: [0], parkedLayers: [], mappedCacheBytes: 96, mappedProtectedShare: 0 },
    sourceReadMode: 'expert-lease-batch',
    expertBatchSize: 2,
    cacheBytes: 320,
    compactLayerBytes: { 1: 64, 2: 64 },
    stagingBytes: 256,
    readConcurrency: 1,
    gpuBudgetBytes: 1024,
    reserveBytes: 128,
    ...policyChange,
  };
  const state = {
    live: 0, reads: 0, leases: 0, encoders: 0, submitted: 0, fences: 0,
    planeWrites: 0, mapWrites: 0, ringBuffers: [], mapAsyncCalls: 0,
    waitRemap: null, failRemap: false, failUnmap: false, failDispose: false, readVerifiedCalls: 0,
  };
  const device = {
    limits: { maxBufferSize: 1024, maxStorageBufferBindingSize: 1024 },
    lost: new Promise(() => {}),
    createBuffer(descriptor) {
      state.live += descriptor.size;
      const buf = {
        ...descriptor,
        data: new Uint8Array(descriptor.size),
        destroyed: false,
        mapped: descriptor.mappedAtCreation === true,
        getMappedRange() { assert(this.mapped); return this.data.buffer; },
        async mapAsync(mode) {
          assert.equal(mode, GPUMapMode.WRITE);
          assert(!this.destroyed && !this.mapped);
          state.mapAsyncCalls++;
          if (state.waitRemap) await state.waitRemap;
          if (state.failRemap) throw Error('injected remap failure');
          this.mapped = true;
        },
        unmap() {
          if (state.failUnmap && this.label === 'compact_expert_staging_ring') throw Error('injected unmap failure');
          this.data = new Uint8Array(structuredClone(this.data.buffer, { transfer: [this.data.buffer] }));
          this.mapped = false;
        },
        destroy() {
          if (state.failDispose) throw Error('injected dispose failure');
          if (!this.destroyed) state.live -= this.size;
          this.destroyed = true;
        },
      };
      if (descriptor.label === 'compact_expert_staging_ring') state.ringBuffers.push(buf);
      return buf;
    },
    createCommandEncoder() {
      state.encoders++;
      const ops = [];
      return {
        copyBufferToBuffer(src, from, dst, to, bytes) {
          ops.push(() => {
            assert(!src.destroyed && !src.mapped);
            dst.data.set(src.data.subarray(from, from + bytes), to);
          });
        },
        finish: () => ops,
      };
    },
    queue: {
      writeBuffer(target, offset, data) {
        if (String(target.label || '').endsWith('_source_map')) state.mapWrites++;
        else state.planeWrites++;
        target.data.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), offset);
      },
      submit(commands) {
        state.submitted++;
        for (const ops of commands) for (const op of ops) op();
      },
      onSubmittedWorkDone() {
        state.fences++;
        return Promise.resolve();
      },
    },
  };
  const rangeLease = {
    maxPartBytes: 48,
    maxRanges: 6,
    memoryBytes: 80,
    concurrency: 1,
    read: async () => { throw Error('Whole expert batches required'); },
    async readMany(parts) {
      state.reads++;
      const bytes = new Uint8Array(parts.reduce((sum, row) => sum + row.length, 0));
      let offset = 0;
      for (const part of parts) {
        bytes.set(source.subarray(part.offset, part.offset + part.length), offset);
        offset += part.length;
      }
      state.leases++;
      return {
        bytes,
        release() {
          state.leases--;
          structuredClone(bytes.buffer, { transfer: [bytes.buffer] });
        },
      };
    },
    ...leaseChange,
  };
  const options = {
    device,
    policy,
    otherGpuBytes,
    readRange: async () => { throw Error('Unowned fallback must not run'); },
    rangeLease,
  };
  const verify = (weights, layer, expert) => {
    const slot = weights.sourceExpertToSlot ? new Uint32Array(weights.sourceExpertToSlot.data.buffer)[expert] : expert;
    for (const [i, role] of ['gate', 'up', 'down'].entries()) {
      assert.deepEqual(
        weights[role].buffer.data.slice(slot * 8, slot * 8 + 8),
        source.slice(layer * 96 + i * 32 + expert * 8, layer * 96 + i * 32 + expert * 8 + 8),
      );
    }
  };
  return { source, plans, policy, state, options, verify };
}

test('fillBatch admits all batch misses into L2 then submits one batched copy', async () => {
  const { plans, state, options, verify } = stagingFixture();
  const cache = new TieredExpertCache(options, plans, 2);
  await cache.preload();
  const readsBefore = state.reads;
  const encodersBefore = state.encoders;
  const submittedBefore = state.submitted;
  const fencesBefore = state.fences;
  const planeWritesBefore = state.planeWrites;
  const weights = await cache.prepare(plans[2], [0, 1], undefined, 'decode');
  verify(weights, 2, 0);
  verify(weights, 2, 1);
  assert.equal(state.reads - readsBefore, 1, 'two misses share one batched storage read');
  assert.equal(state.encoders - encodersBefore, 1, 'post-rememberExpert L2 copies share one encoder');
  assert.equal(state.submitted - submittedBefore, 1, 'post-rememberExpert L2 copies share one submit');
  assert.equal(state.fences - fencesBefore, 1, 'post-rememberExpert L2 copies share one fence');
  assert.equal(state.planeWrites, planeWritesBefore, 'admitted batch performs zero queue.writeBuffer on planes');
  assert.equal(state.ringBuffers.length, 0, 'no staging ring allocated when all experts admit to L2');
  const stats = cache.getStats();
  assert.equal(stats.hitBatchSubmissions, 1);
  assert.equal(stats.batchedHitExperts, 2);
  assert.equal(stats.tiered.mapped.copySubmissions, 1);
  await cache.destroy();
  assert.equal(state.live, 0);
  assert.equal(cache.getStats().residentBytes, 0);
});

test('unadmitted repeat-read misses use reusable MAP_WRITE staging ring with zero plane writeBuffer', async () => {
  const { plans, state, options, verify } = stagingFixture({
    tiered: { residentLayers: [0], parkedLayers: [], mappedCacheBytes: 48, mappedProtectedShare: 0 },
    hostCacheAdmission: 'repeat-read',
    cacheBytes: 272,
  });
  const cache = new TieredExpertCache(options, plans, 2);
  await cache.preload();
  // Fill mappedCacheBytes (48B = 2 experts) so subsequent first-seen misses are skipped by repeat-read.
  await cache.prepare(plans[1], [0, 1], undefined, 'decode');
  assert.equal(cache.getStats().tiered.mapped.evictableBytes, 48);

  const planeWritesBefore = state.planeWrites;
  const encodersBefore = state.encoders;
  const submittedBefore = state.submitted;
  const copySubmissionsBefore = cache.getStats().expertCopySubmissions;
  const firstBatch = await cache.prepare(plans[2], [0, 1], undefined, 'decode');
  verify(firstBatch, 2, 0);
  verify(firstBatch, 2, 1);
  assert.equal(state.planeWrites, planeWritesBefore, 'unadmitted repeat-read misses avoid queue.writeBuffer on planes');
  assert.equal(state.encoders - encodersBefore, 1, 'unadmitted 2-expert batch uses one encoder');
  assert.equal(state.submitted - submittedBefore, 1, 'unadmitted 2-expert batch uses one submit');
  assert.equal(cache.getStats().expertCopySubmissions - copySubmissionsBefore, 1);
  assert.equal(state.ringBuffers.length, 1, 'allocated one bounded staging ring slot');
  assert.equal(state.ringBuffers[0].size, 48);
  assert(cache.getStats().peakStagingBytes <= options.policy.stagingBytes);

  // Let background mapAsync complete so the same ring slot returns to the free list and is reused.
  await turn();
  assert.equal(state.mapAsyncCalls, 1);
  const encodersBeforeReuse = state.encoders;
  const submittedBeforeReuse = state.submitted;
  const secondBatch = await cache.prepare(plans[2], [2, 3], undefined, 'decode');
  verify(secondBatch, 2, 2);
  verify(secondBatch, 2, 3);
  assert.equal(state.planeWrites, planeWritesBefore, 'second unadmitted batch also avoids queue.writeBuffer');
  assert.equal(state.ringBuffers.length, 1, 'existing staging ring slot reused without allocating a second buffer');
  assert.equal(state.encoders - encodersBeforeReuse, 1);
  assert.equal(state.submitted - submittedBeforeReuse, 1);

  await cache.destroy();
  assert.equal(state.live, 0);
  assert.equal(cache.getStats().residentBytes, 0);
  assert(state.ringBuffers.every(buf => buf.destroyed));
});

test('mappedCacheBytes: 0 omits mapped callbacks in TieredExpertCache and uses mapped staging or ring', async () => {
  // Part A: with uploadStaging === 'mapped' and readVerifiedInto, CompactExpertCache.#stage() engages directly.
  const staged = stagingFixture(
    {
      tiered: { residentLayers: [0], parkedLayers: [], mappedCacheBytes: 0, mappedProtectedShare: 0 },
      uploadStaging: 'mapped',
      expertBatchSize: 1,
      cacheBytes: 224,
    },
    {},
  );
  staged.options.rangeLease.readVerifiedInto = async (_shard, offset, target) => {
    staged.state.readVerifiedCalls++;
    target.set(staged.source.subarray(offset, offset + target.byteLength));
    return true;
  };
  const stagedCache = new TieredExpertCache(staged.options, staged.plans, 2);
  await stagedCache.preload();
  const stagedWeights = await stagedCache.prepare(staged.plans[2], [0], undefined, 'decode');
  staged.verify(stagedWeights, 2, 0);
  assert.equal(staged.state.readVerifiedCalls, 3, 'omitting mapped callbacks lets #stage() read directly into mapped staging');
  await stagedCache.destroy();
  assert.equal(staged.state.live, 0);

  // Part B: without readVerifiedInto, both multi-expert #fillBatch and 1-miss #fillSinglePlanes (readConcurrency=3) use the staging ring.
  const ring = stagingFixture(
    {
      tiered: { residentLayers: [0], parkedLayers: [], mappedCacheBytes: 0, mappedProtectedShare: 0 },
      uploadStaging: 'queue',
      readConcurrency: 3,
      expertBatchSize: 2,
      cacheBytes: 224,
      stagingBytes: 336,
    },
    { concurrency: 3, memoryBytes: 144 },
  );
  const ringCache = new TieredExpertCache(ring.options, ring.plans, 2);
  await ringCache.preload();
  const planeWritesBefore = ring.state.planeWrites;
  // Single-miss path routes to #fillSinglePlanes because readConcurrency(3) >= planes.length(3) and !this.#mapped.
  const single = await ringCache.prepare(ring.plans[2], [0], undefined, 'decode');
  ring.verify(single, 2, 0);
  assert.equal(ring.state.planeWrites, planeWritesBefore, 'single-miss #fillSinglePlanes uses staging ring without writeBuffer');
  assert.equal(ring.state.ringBuffers.length, 1);
  await turn();
  // Multi-miss path uses #fillBatch through the same staging ring.
  const multi = await ringCache.prepare(ring.plans[2], [2, 3], undefined, 'decode');
  ring.verify(multi, 2, 2);
  ring.verify(multi, 2, 3);
  assert.equal(ring.state.planeWrites, planeWritesBefore, 'multi-miss #fillBatch uses staging ring without writeBuffer');
  await ringCache.destroy();
  assert.equal(ring.state.live, 0);
  assert.equal(ringCache.getStats().residentBytes, 0);
});

test('staging ring strictly enforces stagingBytes and gpuBudgetBytes with writeBuffer fallback and chunking', async () => {
  // Case A: stagingBytes leaves only 16B (< 24B expertBytes) after rangeLease.memoryBytes -> writeBuffer fallback.
  const tightStaging = stagingFixture(
    { storageMode: 'compact-decode', tiered: null, cacheBytes: 128, compactLayerBytes: null, stagingBytes: 96, expertBatchSize: 2 },
    { memoryBytes: 80, maxPartBytes: 48, maxRanges: 6, concurrency: 1 },
  );
  const tightStats = createRoutedExpertCounters();
  const tightCache = new CompactExpertCache({ ...tightStaging.options, compactLayerCount: 1 }, tightStats);
  const wA = await tightCache.prepare(tightStaging.plans[0], [0, 1], new AbortController().signal);
  tightStaging.verify(wA, 0, 0);
  tightStaging.verify(wA, 0, 1);
  assert.equal(tightStaging.state.ringBuffers.length, 0, 'stagingBytes exhaustion allocates zero ring buffers');
  assert.equal(tightStaging.state.planeWrites, 6, 'falls back cleanly to queue.writeBuffer');
  assert(tightStats.peakStagingBytes <= 96);
  await tightCache.destroy();
  assert.equal(tightStaging.state.live, 0);
  assert.equal(tightStats.residentBytes, 0);

  // Case B: gpuBudgetBytes - reserveBytes leaves only 8B after compact pool (64B) -> writeBuffer fallback.
  const tightGpu = stagingFixture(
    { storageMode: 'compact-decode', tiered: null, cacheBytes: 64, compactLayerBytes: null, stagingBytes: 256, gpuBudgetBytes: 200, reserveBytes: 128, expertBatchSize: 2 },
    { memoryBytes: 80, maxPartBytes: 48, maxRanges: 6, concurrency: 1 },
  );
  const gpuStats = createRoutedExpertCounters();
  const gpuCache = new CompactExpertCache({ ...tightGpu.options, compactLayerCount: 1 }, gpuStats);
  const wB = await gpuCache.prepare(tightGpu.plans[0], [0, 1], new AbortController().signal);
  tightGpu.verify(wB, 0, 0);
  tightGpu.verify(wB, 0, 1);
  assert.equal(tightGpu.state.ringBuffers.length, 0, 'gpuBudgetBytes exhaustion allocates zero ring buffers');
  assert.equal(tightGpu.state.planeWrites, 6, 'falls back cleanly to queue.writeBuffer');
  assert(gpuStats.peakAccountedGpuBytes <= 72);
  await gpuCache.destroy();
  assert.equal(tightGpu.state.live, 0);
  assert.equal(gpuStats.residentBytes, 0);

  // Case C: stagingBytes allows exactly one 24B slot for a 2-expert batch -> chunks cleanly through 1 slot.
  const chunked = stagingFixture(
    { storageMode: 'compact-decode', tiered: null, cacheBytes: 64, compactLayerBytes: null, stagingBytes: 104, expertBatchSize: 2 },
    { memoryBytes: 80, maxPartBytes: 48, maxRanges: 6, concurrency: 1 },
  );
  const chunkStats = createRoutedExpertCounters();
  const chunkCache = new CompactExpertCache({ ...chunked.options, compactLayerCount: 1 }, chunkStats);
  const wC = await chunkCache.prepare(chunked.plans[0], [0, 1], new AbortController().signal);
  chunked.verify(wC, 0, 0);
  chunked.verify(wC, 0, 1);
  assert.equal(chunked.state.ringBuffers.length, 1);
  assert.equal(chunked.state.ringBuffers[0].size, 24);
  assert.equal(chunked.state.planeWrites, 0, 'chunked ring upload still performs zero plane writeBuffer calls');
  assert.equal(chunked.state.submitted, 2, 'two chunks share the single 24B ring slot across two submits');
  assert(chunkStats.peakStagingBytes <= 104);
  await chunkCache.destroy();
  assert.equal(chunked.state.live, 0);
  assert.equal(chunkStats.residentBytes, 0);
});

test('staging ring handles mid-wait abort, remap failure fallback, and clean destroy teardown', async () => {
  // Single 48B slot (stagingBytes=128, memoryBytes=80 -> 48B room = 1 slot).
  const f = stagingFixture(
    { storageMode: 'compact-decode', tiered: null, cacheBytes: 64, compactLayerBytes: null, stagingBytes: 128, expertBatchSize: 2 },
    { memoryBytes: 80, maxPartBytes: 48, maxRanges: 6, concurrency: 1 },
  );
  const stats = createRoutedExpertCounters();
  const cache = new CompactExpertCache({ ...f.options, compactLayerCount: 1 }, stats);
  let releaseRemap;
  f.state.waitRemap = new Promise(resolve => { releaseRemap = resolve; });

  // First prepare uses the single 48B slot and kicks off a pending background mapAsync.
  const first = await cache.prepare(f.plans[0], [0, 1], new AbortController().signal);
  f.verify(first, 0, 0);
  f.verify(first, 0, 1);
  assert.equal(f.state.ringBuffers.length, 1);
  assert.equal(cache.stagingRingBytes, 48);

  // Second prepare waits for the busy slot; aborting mid-wait rejects cleanly without hanging or leaking.
  const abort = new AbortController();
  const waiting = cache.prepare(f.plans[0], [2, 3], abort.signal);
  await turn();
  abort.abort(new DOMException('aborted mid-ring-wait', 'AbortError'));
  await assert.rejects(waiting, /abort/i);
  assert.equal(f.state.leases, 0);

  // Now fail the pending remap -> slot retires cleanly and the next prepare falls back cleanly to writeBuffer.
  f.state.failRemap = true;
  releaseRemap();
  await turn();
  await turn();
  assert.equal(cache.stagingRingBytes, 0, 'failed remap retires the ring slot immediately');
  assert.equal(f.state.ringBuffers[0].destroyed, true);

  // Re-allow remap for a fresh slot, pause its remap, and confirm destroy() awaits remap settlement before retiring.
  f.state.failRemap = false;
  let releaseTeardownRemap;
  f.state.waitRemap = new Promise(resolve => { releaseTeardownRemap = resolve; });
  const recovered = await cache.prepare(f.plans[0], [2, 3], new AbortController().signal);
  f.verify(recovered, 0, 2);
  f.verify(recovered, 0, 3);
  assert.equal(cache.stagingRingBytes, 48);

  let destroyed = false;
  const destroying = cache.destroy().then(() => { destroyed = true; });
  await turn();
  assert.equal(destroyed, false, 'destroy() waits for pending background mapAsync before retiring ring buffers');
  releaseTeardownRemap();
  await destroying;
  assert.equal(cache.stagingRingBytes, 0);
  assert.equal(stats.residentBytes, 0);
  assert.equal(f.state.live, 0);
  assert(f.state.ringBuffers.every(buf => buf.destroyed));
});

test('staging ring reserves peer MappedExpertUploadCache writer bytes so coexistence never overruns stagingBytes', async () => {
  // stagingBytes=128, rangeLease.memoryBytes=80 -> 48B remaining.
  // MappedExpertUploadCache reserves lanes(1)*expertBytes(24)=24B, leaving 24B for CompactStagingRing (1 slot).
  const f = stagingFixture({
    hostCacheAdmissionPhase: 'decode',
    stagingBytes: 128,
    expertBatchSize: 2,
    readConcurrency: 1,
  });
  const cache = new TieredExpertCache(f.options, f.plans, 2);
  await cache.preload();
  const planeWritesBefore = f.state.planeWrites;

  // Unadmitted prefill allocates at most a 24B staging ring slot (leaving 24B reserved for L2 admit).
  const prefillWeights = await cache.prepare(f.plans[2], [0, 1], undefined, 'prefill');
  f.verify(prefillWeights, 2, 0);
  f.verify(prefillWeights, 2, 1);
  assert.equal(f.state.ringBuffers.length, 1);
  assert.equal(f.state.ringBuffers[0].size, 24, 'ring leaves mappedWriterBudget (24B) untouched inside stagingBytes');
  assert.equal(f.state.planeWrites, planeWritesBefore);

  // Subsequent decode admits into MappedExpertUploadCache without starvation or stagingBytes overrun.
  const decodeWeights = await cache.prepare(f.plans[2], [2, 3], undefined, 'decode');
  f.verify(decodeWeights, 2, 2);
  f.verify(decodeWeights, 2, 3);
  assert.equal(cache.getStats().tiered.mapped.evictableBytes, 48);
  assert(cache.getStats().peakStagingBytes <= 128, `peakStagingBytes ${cache.getStats().peakStagingBytes} must not exceed 128`);
  assert.equal(cache.getStats().peakStagingBytes, 128, 'sampleStaging accounts for lease(80) + ring(24) + mapped writer(24)');

  await cache.destroy();
  assert.equal(f.state.live, 0);
  assert.equal(cache.getStats().residentBytes, 0);
});

test('staging ring respects reservedCacheGpuBytes so lazy compact pools and L2 admissions never fail under tight gpuBudgetBytes', async () => {
  // cacheUpperBytes = resident(96) + compact1(64) + compact2(64) + mapped(96) = 320.
  // gpuBudgetBytes(472) - reserveBytes(128) = 344 -> exactly 24B headroom beyond cacheUpperBytes.
  const f = stagingFixture({
    hostCacheAdmissionPhase: 'decode',
    gpuBudgetBytes: 472,
    reserveBytes: 128,
    stagingBytes: 256,
    expertBatchSize: 2,
    readConcurrency: 1,
  });
  const cache = new TieredExpertCache(f.options, f.plans, 2);
  await cache.preload();

  // Layer 1 pool and L2 mappedCache are still unallocated (residentBytes=96), yet ring must cap itself to 24B.
  const prefillL2 = await cache.prepare(f.plans[2], [0, 1], undefined, 'prefill');
  f.verify(prefillL2, 2, 0);
  f.verify(prefillL2, 2, 1);
  assert.equal(f.state.ringBuffers.length, 1);
  assert.equal(f.state.ringBuffers[0].size, 24, 'ring cannot steal GPU headroom reserved for lazy pools/L2');

  // Now touch lazy layer 1 compact pool and fill all 96B of mappedCacheBytes in decode -> must succeed cleanly.
  const decodeL1A = await cache.prepare(f.plans[1], [0, 1], undefined, 'decode');
  f.verify(decodeL1A, 1, 0);
  f.verify(decodeL1A, 1, 1);
  const decodeL1B = await cache.prepare(f.plans[1], [2, 3], undefined, 'decode');
  f.verify(decodeL1B, 1, 2);
  f.verify(decodeL1B, 1, 3);
  assert.equal(cache.getStats().tiered.mapped.evictableBytes, 96);
  assert(cache.getStats().peakAccountedGpuBytes <= 344, `peakAccountedGpuBytes ${cache.getStats().peakAccountedGpuBytes} must stay <= 344`);

  await cache.destroy();
  assert.equal(f.state.live, 0);
  assert.equal(cache.getStats().residentBytes, 0);
});

test('unmap throw retires poisoned slot cleanly and remap+dispose failure drains waiters without hanging', async () => {
  const f = stagingFixture(
    { storageMode: 'compact-decode', tiered: null, cacheBytes: 64, compactLayerBytes: null, stagingBytes: 128, expertBatchSize: 2 },
    { memoryBytes: 80, maxPartBytes: 48, maxRanges: 6, concurrency: 1 },
  );
  const stats = createRoutedExpertCounters();
  const cache = new CompactExpertCache({ ...f.options, compactLayerCount: 1 }, stats);

  // Part A: unmap() throw retires the slot (never returns a view===null zombie to #free), and next prepare recovers cleanly.
  f.state.failUnmap = true;
  await assert.rejects(cache.prepare(f.plans[0], [0, 1], new AbortController().signal), /unmap failure/);
  assert.equal(cache.stagingRingBytes, 0, 'poisoned unmap slot is retired immediately');
  assert.equal(f.state.ringBuffers[0].destroyed, true);
  f.state.failUnmap = false;
  const recovered = await cache.prepare(f.plans[0], [0, 1], new AbortController().signal);
  f.verify(recovered, 0, 0);
  f.verify(recovered, 0, 1);
  assert.equal(f.state.ringBuffers.length, 2, 'fresh healthy slot allocated after poisoned slot retirement');
  await turn();

  // Part B: remap rejection combined with buffer.destroy() failure still drains waiting callers (no hang) and retries on destroy().
  let releaseRemap;
  f.state.waitRemap = new Promise(resolve => { releaseRemap = resolve; });
  const third = await cache.prepare(f.plans[0], [2, 3], new AbortController().signal);
  f.verify(third, 0, 2);
  f.verify(third, 0, 3);
  const planeWritesBefore = f.state.planeWrites;
  const waiterPrep = cache.prepare(f.plans[0], [0, 1], new AbortController().signal);
  await turn();
  f.state.failRemap = true;
  f.state.failDispose = true;
  releaseRemap();
  const fellBack = await waiterPrep;
  f.verify(fellBack, 0, 0);
  f.verify(fellBack, 0, 1);
  assert(f.state.planeWrites > planeWritesBefore, 'waiter drained on unusable slot and completed via writeBuffer fallback');

  // Retryable destroy cleans up the broken slot once disposal succeeds.
  await assert.rejects(cache.destroy(), /cleanup failed/);
  assert(f.state.live > 0);
  f.state.failDispose = false;
  await cache.destroy();
  assert.equal(f.state.live, 0);
  assert.equal(stats.residentBytes, 0);
  assert.equal(cache.stagingRingBytes, 0);
});
