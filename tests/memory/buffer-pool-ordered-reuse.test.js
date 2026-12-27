import assert from 'node:assert/strict';
import { BufferPool, BufferUsage } from '../../src/memory/buffer-pool.js';
import { DEFAULT_BUFFER_POOL_CONFIG } from '../../src/config/schema/runtime/buffer-pool.schema.js';
import { getDeviceMemorySnapshot, setDeviceMemoryBudget } from '../../src/memory/device-budget.js';

function createFakeDevice() {
  const device = {
    created: 0,
    destroyed: 0,
    lost: new Promise(() => {}),
    limits: { maxBufferSize: 2 ** 28, maxStorageBufferBindingSize: 2 ** 28 },
    queue: { onSubmittedWorkDone: async () => {} },
    createBuffer({ size, usage }) {
      device.created += 1;
      return { size, usage, destroy() { device.destroyed += 1; } };
    },
  };
  setDeviceMemoryBudget(device, 2 ** 30);
  return device;
}

function createPool(device, overrides = {}) {
  const config = structuredClone(DEFAULT_BUFFER_POOL_CONFIG);
  Object.assign(config.limits, overrides);
  return new BufferPool(false, config, device);
}

// One step of a caller that always asks for the same sequence.
const SEQUENCE = [
  [64, BufferUsage.STORAGE], [64, BufferUsage.STORAGE], [4096, BufferUsage.STORAGE],
  [64, BufferUsage.STORAGE], [80, BufferUsage.UNIFORM], [64, BufferUsage.STORAGE],
];
const acquireSequence = (pool, sequence = SEQUENCE) => sequence.map(([size, usage]) => pool.acquire(size, usage, 'step'));

// 1. A repeated step sees the same buffer at every position, and nothing is re-created.
{
  const device = createFakeDevice();
  const pool = createPool(device);
  assert.equal(pool.beginOrderedReuse([]), true);
  const first = acquireSequence(pool);
  for (const buffer of first) pool.release(buffer);
  let held = pool.endOrderedReuse();
  assert.deepEqual(held, first, 'held buffers keep acquisition order');
  const reserveBytes = first.reduce((sum, buffer) => sum + buffer.size, 0);
  assert.deepEqual(pool.getStats().orderedReuse, { bytes: reserveBytes, peakBytes: reserveBytes });
  const createdAfterFirst = device.created;

  for (let step = 0; step < 3; step += 1) {
    assert.equal(pool.beginOrderedReuse(held), true);
    assert.equal(held.length, 0, 'the pool takes the reserve it is given');
    const next = acquireSequence(pool);
    next.forEach((buffer, index) => assert.equal(buffer, first[index], `step ${step} position ${index}`));
    // Release in a different order than acquisition: order of release must not matter.
    for (const buffer of [...next].reverse()) pool.release(buffer);
    held = pool.endOrderedReuse();
    assert.deepEqual(held, first);
  }
  assert.equal(device.created, createdAfterFirst, 'no buffer created after the first step');
  assert.equal(device.destroyed, 0);

  pool.releaseOrderedReuse(held);
  assert.deepEqual(pool.getStats().orderedReuse, { bytes: 0, peakBytes: reserveBytes });
  pool.destroy();
  await pool.settleDeferredDestruction();
  assert.equal(getDeviceMemorySnapshot(device).liveBytes, 0, 'held buffers are returned and freed with the pool');
}

// 2. More same-size buffers than the per-bucket limit: the plain pool destroys the excess after
//    every step, ordered reuse keeps all of them.
{
  const many = Array.from({ length: 6 }, () => [64, BufferUsage.STORAGE]);

  const plainDevice = createFakeDevice();
  const plain = createPool(plainDevice, { maxBuffersPerBucket: 2 });
  for (let step = 0; step < 3; step += 1) {
    for (const buffer of acquireSequence(plain, many)) plain.release(buffer);
    await plain.settleDeferredDestruction();
  }
  assert.equal(plainDevice.created, 6 + 4 + 4, 'plain pool re-creates the excess every step');
  assert.equal(plainDevice.destroyed, 12);

  const device = createFakeDevice();
  const pool = createPool(device, { maxBuffersPerBucket: 2 });
  let held = [];
  for (let step = 0; step < 3; step += 1) {
    pool.beginOrderedReuse(held);
    for (const buffer of acquireSequence(pool, many)) pool.release(buffer);
    held = pool.endOrderedReuse();
    await pool.settleDeferredDestruction();
  }
  assert.equal(device.created, 6, 'ordered reuse creates each buffer once');
  assert.equal(device.destroyed, 0);
  pool.releaseOrderedReuse(held);
  await pool.settleDeferredDestruction();
  assert.equal(device.destroyed, 4, 'returning held buffers applies the normal per-bucket limit');
}

// 3. A changed sequence falls back to the pool and becomes the next order.
{
  const device = createFakeDevice();
  const pool = createPool(device);
  pool.beginOrderedReuse([]);
  const first = acquireSequence(pool);
  for (const buffer of first) pool.release(buffer);
  const held = pool.endOrderedReuse();

  const changed = [[64, BufferUsage.STORAGE], [8192, BufferUsage.STORAGE], [64, BufferUsage.STORAGE]];
  pool.beginOrderedReuse(held);
  const next = acquireSequence(pool, changed);
  assert.equal(next[0], first[0], 'matching prefix is reused in place');
  assert.ok(!first.includes(next[1]), 'a size the previous step did not have is a new buffer');
  assert.ok(first.includes(next[2]), 'after the mismatch the rest comes from the pool');
  for (const buffer of next) pool.release(buffer);
  assert.deepEqual(pool.endOrderedReuse(), next, 'the new sequence is what the next step will see');
}

// 4. Only buffers both acquired and released inside the step are held.
{
  const device = createFakeDevice();
  const pool = createPool(device);
  const outside = pool.acquire(64, BufferUsage.STORAGE, 'before');
  pool.beginOrderedReuse([]);
  const kept = pool.acquire(64, BufferUsage.STORAGE, 'still_in_use');
  const returned = pool.acquire(64, BufferUsage.STORAGE, 'returned');
  const dropped = pool.acquire(64, BufferUsage.STORAGE, 'discarded');
  pool.release(outside);
  pool.release(returned);
  pool.discard(dropped);
  assert.deepEqual(pool.endOrderedReuse(), [returned]);
  assert.equal(pool.isActiveBuffer(kept), true, 'a buffer still in use stays with its owner');
  assert.equal(pool.acquire(64, BufferUsage.STORAGE, 'after'), outside, 'a buffer from outside the step went to the pool');
  pool.release(kept);
  await pool.settleDeferredDestruction();
  assert.equal(device.destroyed, 1, 'a discarded buffer is destroyed, not held');
}

// 5. A second ordered step cannot start inside the first; its buffers go back to the pool.
{
  const device = createFakeDevice();
  const pool = createPool(device);
  pool.beginOrderedReuse([]);
  const spare = pool.acquire(64, BufferUsage.STORAGE, 'spare');
  pool.release(spare);
  const held = pool.endOrderedReuse();
  assert.equal(pool.beginOrderedReuse([]), true);
  assert.equal(pool.beginOrderedReuse(held), false);
  assert.deepEqual(pool.endOrderedReuse(), []);
  assert.equal(pool.acquire(64, BufferUsage.STORAGE, 'after'), spare, 'refused buffers are available from the pool');
}

// 6. A reserve stays reclaimable: a budget trim takes it once the buckets are empty.
{
  const device = createFakeDevice();
  const config = structuredClone(DEFAULT_BUFFER_POOL_CONFIG);
  config.budget = { ...config.budget, maxTotalBytes: 4 * 65536, highWatermarkRatio: 0.9, emergencyTrimTargetRatio: 0.25 };
  const pool = new BufferPool(false, config, device);
  pool.beginOrderedReuse([]);
  const stepBuffers = [0, 1, 2].map(() => pool.acquire(65536, BufferUsage.STORAGE, 'step'));
  for (const buffer of stepBuffers) pool.release(buffer);
  const held = pool.endOrderedReuse();
  assert.equal(held.length, 3);
  assert.equal(pool.getCurrentBytesAllocated(), 3 * 65536, 'held buffers stay charged like pooled ones');

  // Outside any ordered step, an allocation of another size crosses the high watermark.
  const other = pool.acquire(2 * 65536, BufferUsage.STORAGE, 'other');
  assert.equal(held.length, 0, 'the trim emptied the reserve in place');
  assert.equal(pool.getCurrentBytesAllocated(), 65536 + 2 * 65536, 'two held buffers were evicted to reach the trim target');
  assert.equal(pool.beginOrderedReuse(held), true, 'an emptied reserve is simply a first step again');
  pool.endOrderedReuse();
  pool.release(other);
}

// 7. clearPool and destroy leave nothing behind, and a reserve returned twice is pooled once.
{
  const device = createFakeDevice();
  const pool = createPool(device);
  pool.beginOrderedReuse([]);
  for (const buffer of acquireSequence(pool)) pool.release(buffer);
  const held = pool.endOrderedReuse();
  const copy = [...held];
  pool.releaseOrderedReuse(copy);
  assert.equal(copy.length, SEQUENCE.length, 'an array the pool did not hand out is ignored');
  pool.clearPool();
  assert.equal(held.length, 0);
  pool.releaseOrderedReuse(held);
  await pool.settleDeferredDestruction();
  assert.equal(device.destroyed, SEQUENCE.length);
  assert.equal(getDeviceMemorySnapshot(device).liveBytes, 0);

  pool.beginOrderedReuse([]);
  const active = pool.acquire(64, BufferUsage.STORAGE, 'active');
  const done = pool.acquire(64, BufferUsage.STORAGE, 'done');
  pool.release(done);
  pool.destroy();
  await pool.settleDeferredDestruction();
  assert.equal(getDeviceMemorySnapshot(device).liveBytes, 0, 'destroy during a step frees held and active buffers');
  assert.ok(active);
}

// A fixed idle limit counts bucket bytes, including buffers held between ordered steps.
{
  const device = createFakeDevice();
  device.limits.maxBufferSize = 4096;
  const pool = createPool(device, { maxIdleBytes: 2048 });
  pool.beginOrderedReuse();
  const a = pool.acquire(800);
  const b = pool.acquire(800);
  const c = pool.acquire(800);
  for (const item of [a, b, c]) pool.release(item);
  const held = pool.endOrderedReuse();
  const idle = () => {
    const stats = pool.getStats();
    return stats.resources.reusable.bytes + stats.orderedReuse.bytes;
  };
  assert.equal(idle(), 2048, 'a third buffer does not fit beside the reserve');
  pool.release(pool.acquire(4096));
  assert.ok(idle() <= 2048);
  pool.releaseOrderedReuse(held);
  assert.equal(idle(), 2048, 'moving reserve to buckets does not double charge it');
  const reused = pool.acquire(800);
  assert.equal(idle(), 1024);
  pool.release(reused);
  pool.clearPool();
  assert.equal(idle(), 0);
  pool.release(pool.acquire(2048));
  assert.equal(idle(), 2048);
  pool.destroy();
  await pool.settleDeferredDestruction();
  assert.equal(device.created, device.destroyed);
}

// The automatic limit follows the device: 1 GiB here, where only one of these buffers fits.
{
  const device = createFakeDevice();
  device.limits.maxBufferSize = device.limits.maxStorageBufferBindingSize = 768 * 1024 * 1024;
  setDeviceMemoryBudget(device, null);
  const pool = createPool(device);
  const [older, newer] = [pool.acquire(600 * 1024 * 1024), pool.acquire(700 * 1024 * 1024)];
  pool.release(older);
  pool.release(newer);
  const { reusable, deferredCleanup } = pool.getStats().resources;
  assert.deepEqual([reusable.bytes, deferredCleanup.bytes], [newer.size, older.size]);
  pool.destroy();
  await pool.settleDeferredDestruction();
  assert.equal(device.created, device.destroyed);
}

// A buffer that cannot fit beside a reserve is retired without emptying the buckets first.
{
  const device = createFakeDevice();
  const pool = createPool(device, { maxIdleBytes: 3072 });
  pool.beginOrderedReuse();
  const step = [pool.acquire(1024), pool.acquire(1024)];
  step.forEach(buffer => pool.release(buffer));
  pool.endOrderedReuse();
  const [bucketed, large] = [pool.acquire(512), pool.acquire(2048)];
  pool.release(bucketed);
  pool.release(large);
  assert.equal(pool.acquire(512), bucketed);
  // Taking from a bucket is not room beside the reserve: the limit holds after repeated use.
  pool.release(bucketed);
  assert.equal(pool.acquire(512), bucketed);
  pool.release(pool.acquire(2048));
  const { resources, orderedReuse } = pool.getStats();
  assert.ok(resources.reusable.bytes + orderedReuse.bytes <= 3072);
  pool.destroy();
  await pool.settleDeferredDestruction();
  assert.equal(device.created, device.destroyed);
}

{
  const device = createFakeDevice();
  assert.throws(() => createPool(device, { maxIdleBytes: -1 }), /maxIdleBytes/);
  const pool = createPool(device, { maxIdleBytes: 1024 });
  const first = pool.acquire(512);
  const larger = pool.acquire(1024);
  pool.release(first);
  pool.release(larger);
  assert.equal(pool.getStats().resources.reusable.bytes, 1024);
  assert.equal(pool.acquire(1024), larger);
  assert.equal(pool.getStats().resources.deferredCleanup.bytes, 512);
  pool.destroy();
  await pool.settleDeferredDestruction();
  assert.equal(device.created, device.destroyed);
}

console.log('buffer-pool-ordered-reuse.test: passed');
