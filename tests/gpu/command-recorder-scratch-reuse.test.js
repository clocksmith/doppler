import assert from 'node:assert/strict';

globalThis.GPUBufferUsage = {
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
  INDIRECT: 0x0100,
  QUERY_RESOLVE: 0x0200,
};

globalThis.GPUMapMode = { READ: 1 << 0, WRITE: 1 << 1 };

const { CommandRecorder } = await import('../../src/gpu/command-recorder.js');
const { FEATURES, setDevice } = await import('../../src/gpu/device.js');
const {
  BufferUsage,
  destroyBufferPool,
  getBufferPool,
  isBufferActive,
} = await import('../../src/memory/buffer-pool.js');
const { executeGroupedProjection } = await import('../../src/gpu/kernels/moe-grouped.js');
const { ggufBlockBytes } = await import('../../src/formats/gguf/block-storage.js');

class FakeBuffer {
  constructor({ size, usage, label }) {
    this.size = size;
    this.usage = usage;
    this.label = label;
    this.destroyed = false;
  }
  async mapAsync() {}
  getMappedRange(_offset = 0, size = this.size) { return new ArrayBuffer(size); }
  unmap() {}
  destroy() { this.destroyed = true; }
}

function createFakeDevice(options = {}) {
  const createdBuffers = [];
  const computePasses = [];
  let submitCount = 0;
  let createCount = 0;
  let pendingWorkResolve = null;
  let pendingWorkReject = null;
  const deferWorkDone = options.deferWorkDone === true;
  const features = new Set(options.features ?? []);

  const queue = {
    submit() {
      submitCount += 1;
      if (options.submitThrowsAt === submitCount) {
        throw new Error(`injected submit failure at ${submitCount}`);
      }
    },
    writeBuffer() {},
    onSubmittedWorkDone() {
      if (options.rejectSubmitted) {
        return Promise.reject(new Error('device lost'));
      }
      if (deferWorkDone) {
        return new Promise((resolve, reject) => {
          pendingWorkResolve = resolve;
          pendingWorkReject = reject;
        });
      }
      return Promise.resolve();
    },
  };

  return {
    createdBuffers,
    computePasses,
    get submitCount() { return submitCount; },
    resolveWorkDone() { pendingWorkResolve?.(); },
    rejectWorkDone(error = new Error('device lost')) { pendingWorkReject?.(error); },
    queue,
    features,
    limits: {
      maxStorageBufferBindingSize: 16 * 1024 * 1024,
      maxBufferSize: 16 * 1024 * 1024,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupSizeY: 1,
      maxComputeWorkgroupSizeZ: 1,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupStorageSize: 16384,
      maxStorageBuffersPerShaderStage: 8,
      maxUniformBufferBindingSize: 65536,
      maxComputeWorkgroupsPerDimension: 65535,
      maxQuerySetSize: 64,
    },
    createBuffer({ size, usage, label = '' }) {
      createCount += 1;
      if (options.throwCreateBufferAt === createCount) {
        throw new Error(`injected createBuffer failure at ${createCount}`);
      }
      const buffer = new FakeBuffer({ size, usage, label });
      createdBuffers.push(buffer);
      return buffer;
    },
    createQuerySet() { return { destroy() {} }; },
    createBindGroup(descriptor) { return { descriptor }; },
    createCommandEncoder() {
      return {
        beginComputePass(descriptor = {}) {
          const pass = { descriptor, ended: false, dispatches: 0 };
          computePasses.push(pass);
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() { pass.dispatches += 1; },
            dispatchWorkgroupsIndirect() { pass.dispatches += 1; },
            end() { pass.ended = true; },
          };
        },
        copyBufferToBuffer() {},
        resolveQuerySet() {},
        finish() { return { finished: true }; },
      };
    },
  };
}

// 1. Keying by (key, exact byteLength, usage), device isolation, zero premature release,
//    retireBuffer/reclaimRetiredBuffers immunity, and submit cleanup.
{
  const deviceA = createFakeDevice();
  const deviceB = createFakeDevice();
  setDevice(deviceA, { platformConfig: null });
  try {
    const poolA = getBufferPool(deviceA);
    const poolB = getBufferPool(deviceB);
    const recA = new CommandRecorder(deviceA, 'scratch_a');
    const recB = new CommandRecorder(deviceB, 'scratch_b');

    const s1 = recA.acquireScratchBuffer('moe_grouped_down', 4096, BufferUsage.STORAGE, 'moe_grouped_down');
    const s1Again = recA.acquireScratchBuffer('moe_grouped_down', 4096, BufferUsage.STORAGE, 'moe_grouped_down');
    assert.equal(s1Again, s1, 'same (key, exact byteLength, usage) reuses identical GPUBuffer');

    // Different key, size, or usage acquires distinct buffers even if bucket size matches.
    const sDiffKey = recA.acquireScratchBuffer('moe_grouped_gu', 4096, BufferUsage.STORAGE, 'moe_grouped_gu');
    const sDiffSize = recA.acquireScratchBuffer('moe_grouped_down', 4092, BufferUsage.STORAGE, 'moe_grouped_down');
    const sDiffUsage = recA.acquireScratchBuffer(
      'moe_grouped_down',
      4096,
      GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC,
      'moe_grouped_down'
    );
    assert.equal(new Set([s1, sDiffKey, sDiffSize, sDiffUsage]).size, 4);

    // Device isolation: recB uses deviceB's pool even though currentDevice() is deviceA!
    const sB = recB.acquireScratchBuffer('moe_grouped_down', 4096, BufferUsage.STORAGE, 'moe_grouped_down');
    assert.equal(deviceB.createdBuffers.includes(sB), true);
    assert.equal(deviceA.createdBuffers.includes(sB), false);
    assert.equal(poolB.getStats().activeBuffers, 1);
    assert.equal(poolA.getStats().activeBuffers, 4);

    // Ordinary retired buffer IS reclaimed after submitPartial, while scratch buffer is IMMUNE.
    const ordinary = poolA.acquire(1024, BufferUsage.STORAGE, 'ordinary');
    recA.retireBuffer(ordinary);
    recA.retireBuffer(s1);
    recA.submitPartial();
    recA.reclaimRetiredBuffers();
    assert.equal(isBufferActive(ordinary), false, 'ordinary retired buffer reclaimed after partial submit');
    assert.equal(isBufferActive(s1), true, 'scratch buffer must remain active and immune to retire/reclaim');
    assert.equal(
      recA.acquireScratchBuffer('moe_grouped_down', 4096, BufferUsage.STORAGE, 'moe_grouped_down'),
      s1,
      'scratch remains reusable after submitPartial'
    );

    // Zero premature release before submitAndWait.
    assert.equal(poolA.getStats().activeBuffers, 4);
    await recA.submitAndWait();
    assert.equal(poolA.getStats().activeBuffers, 0, 'submitAndWait releases all scratch buffers to pool');
    assert.equal(isBufferActive(s1), false);
    assert.throws(() => recA.acquireScratchBuffer('moe_grouped_down', 4096), /after submit/);

    await recB.submitAndWait();
    assert.equal(poolB.getStats().activeBuffers, 0);
  } finally {
    destroyBufferPool(deviceA);
    destroyBufferPool(deviceB);
    setDevice(null, { platformConfig: null });
  }
}

// 2. submitPartial + abort waits for queue completion (or discards on queue rejection),
//    deferred cleanup + repeated cleanup idempotency, and final submit failure cleanup.
{
  // 2a. Abort after submitPartial waits for onSubmittedWorkDone before releasing.
  const device = createFakeDevice({ deferWorkDone: true });
  setDevice(device, { platformConfig: null });
  try {
    const pool = getBufferPool(device);
    const rec = new CommandRecorder(device, 'partial_abort');
    const s = rec.acquireScratchBuffer('moe_grouped_down', 2048);
    rec.submitPartial();
    const abortPromise = rec.abort();
    assert.equal(isBufferActive(s), true, 'abort after submitPartial must wait for queue completion');
    device.resolveWorkDone();
    await abortPromise;
    assert.equal(pool.getStats().activeBuffers, 0);
    // Repeated abort is safe and idempotent.
    await rec.abort();
    assert.equal(pool.getStats().activeBuffers, 0);
  } finally {
    destroyBufferPool(device);
    setDevice(null, { platformConfig: null });
  }

  // 2b. Abort after submitPartial with device loss discards scratch buffers.
  const lossDevice = createFakeDevice({ rejectSubmitted: true });
  setDevice(lossDevice, { platformConfig: null });
  try {
    const pool = getBufferPool(lossDevice);
    const rec = new CommandRecorder(lossDevice, 'partial_abort_loss');
    const s = rec.acquireScratchBuffer('moe_grouped_down', 2048);
    rec.submitPartial();
    await rec.abort();
    assert.equal(isBufferActive(s), false);
    assert.equal(pool.getStats().activeBuffers, 0);
    assert.equal(pool.getStats().resources.reusable.count, 0, 'queue failure must not return scratch to reusable pool');
    assert.equal(pool.getStats().resources.deferredCleanup.count, 1, 'queue failure discards pooled scratch to deferred cleanup');
  } finally {
    destroyBufferPool(lossDevice);
    setDevice(null, { platformConfig: null });
  }

  // 2c. Final submit() throw releases immediately when submissionCount === 0,
  //     and waits for queue completion when submissionCount > 0.
  for (const afterPartial of [false, true]) {
    const failDevice = createFakeDevice({ submitThrowsAt: afterPartial ? 2 : 1, deferWorkDone: afterPartial });
    setDevice(failDevice, { platformConfig: null });
    try {
      const pool = getBufferPool(failDevice);
      const rec = new CommandRecorder(failDevice, 'submit_fail');
      const s = rec.acquireScratchBuffer('moe_grouped_down', 2048);
      if (afterPartial) rec.submitPartial();
      assert.throws(() => rec.submit(), /injected submit failure/);
      if (afterPartial) {
        assert.equal(isBufferActive(s), true);
        failDevice.resolveWorkDone();
        await rec.abort();
      }
      assert.equal(pool.getStats().activeBuffers, 0);
    } finally {
      destroyBufferPool(failDevice);
      setDevice(null, { platformConfig: null });
    }
  }

  // 2d. Deferred cleanup & repeated completeDeferredCleanup + profile on/off.
  for (const profile of [false, true]) {
    const device = createFakeDevice({ features: profile ? [FEATURES.TIMESTAMP_QUERY] : [] });
    setDevice(device, { platformConfig: null });
    try {
      const pool = getBufferPool(device);
      const rec = new CommandRecorder(device, `deferred_${profile}`, { profile });
      const s = rec.acquireScratchBuffer('moe_grouped_down', 2048);
      rec.submit({ cleanup: 'deferred' });
      assert.equal(isBufferActive(s), true, 'deferred cleanup retains scratch until completeDeferredCleanup');
      await rec.completeDeferredCleanup();
      assert.equal(pool.getStats().activeBuffers, 0);
      await rec.completeDeferredCleanup();
      assert.equal(pool.getStats().activeBuffers, 0);
    } finally {
      destroyBufferPool(device);
      setDevice(null, { platformConfig: null });
    }
  }
}

// 3. Injected acquisition OOM + withScratchLease overlap guard + finally release.
{
  const device = createFakeDevice({ throwCreateBufferAt: 2 });
  setDevice(device, { platformConfig: null });
  try {
    const pool = getBufferPool(device);
    const rec = new CommandRecorder(device, 'oom_acquire');
    await assert.rejects(
      rec.withScratchLease('moe_grouped_prefill', async () => {
        rec.acquireScratchBuffer('first', 1024);
        rec.acquireScratchBuffer('second', 1024);
      }),
      /injected createBuffer failure/
    );
    // First buffer was registered synchronously before second threw; abort cleans it with zero leaks.
    assert.equal(pool.getStats().activeBuffers, 1);
    await rec.abort();
    assert.equal(pool.getStats().activeBuffers, 0);
  } finally {
    destroyBufferPool(device);
    setDevice(null, { platformConfig: null });
  }

  const device2 = createFakeDevice();
  setDevice(device2, { platformConfig: null });
  try {
    const rec = new CommandRecorder(device2, 'lease_overlap');
    let releaseFirst = null;
    const firstEntered = new Promise((resolve) => {
      releaseFirst = resolve;
    });
    const gate = new Promise((resolve) => {
      setTimeout(resolve, 10);
    });
    const p1 = rec.withScratchLease('moe_grouped_prefill', async () => {
      releaseFirst();
      await gate;
      return 'first-ok';
    });
    await firstEntered;
    await assert.rejects(
      rec.withScratchLease('moe_grouped_prefill', async () => 'overlap'),
      /Overlapping scratch lease/
    );
    assert.equal(await p1, 'first-ok');
    // Sequential invocation after lease release succeeds, and errors also release the lease.
    await assert.rejects(
      rec.withScratchLease('moe_grouped_prefill', async () => { throw new Error('dispatch fail'); }),
      /dispatch fail/
    );
    assert.equal(await rec.withScratchLease('moe_grouped_prefill', async () => 'after-error-ok'), 'after-error-ok');
    await rec.submitAndWait();
  } finally {
    destroyBufferPool(device2);
    setDevice(null, { platformConfig: null });
  }
}

// 4. executeGroupedProjection rejects outputBuffer aliasing input, schedule, indirect, or weights.
{
  const device = createFakeDevice();
  setDevice(device, { platformConfig: null });
  try {
    const shape = { numTokens: 4, numExperts: 4, topK: 2, hiddenSize: 64, intermediateSize: 32 };
    const wSize = Math.ceil(ggufBlockBytes([4, 32, 64], 'q4_0') / 4) * 4;
    const mk = (size, usage = GPUBufferUsage.STORAGE) => device.createBuffer({ size, usage });
    const input = { dtype: 'f32', shape: [4, 64], buffer: mk(4 * 64 * 4) };
    const gate = { dtype: 'q4_0', layout: 'row', shape: [4, 32, 64], buffer: mk(wSize) };
    const up = { dtype: 'q4_0', layout: 'row', shape: [4, 32, 64], buffer: mk(wSize) };
    const groups = mk(4 * 64 * 4);
    const indirect = mk(24, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT);
    // Aliasing outputBuffer to groups (same size or larger) must fail closed.
    const aliasedGroups = mk(8 * 64 * 4);
    await assert.rejects(
      executeGroupedProjection(null, 'moe_grouped_gu', input, gate, up, aliasedGroups, indirect, {
        ...shape,
        outputBuffer: aliasedGroups,
      }),
      /must not alias/
    );
    // Undersized outputBuffer fails closed.
    await assert.rejects(
      executeGroupedProjection(null, 'moe_grouped_gu', input, gate, up, groups, indirect, {
        ...shape,
        outputBuffer: mk(16),
      }),
      /undersized/
    );
  } finally {
    destroyBufferPool(device);
    setDevice(null, { platformConfig: null });
  }
}

console.log('command-recorder-scratch-reuse.test: ok');
