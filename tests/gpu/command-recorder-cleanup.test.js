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

globalThis.GPUMapMode = {
  READ: 1 << 0,
  WRITE: 1 << 1,
};

const { CommandRecorder } = await import('../../src/gpu/command-recorder.js');
const { beginImmediateDispatchProfile, dispatch } = await import('../../src/gpu/kernels/dispatch.js');
const { FEATURES, setDevice } = await import('../../src/gpu/device.js');
const { configurePerfGuards } = await import('../../src/debug/perf-guards.js');
const { resetUniformCache } = await import('../../src/gpu/uniform-cache.js');
const { setRuntimeConfig, resetRuntimeConfig } = await import('../../src/config/runtime.js');
const {
  acquireBuffer,
  destroyBufferPool,
  getBufferPool,
  markPersistentBuffer,
  releaseBuffer,
} = await import('../../src/memory/buffer-pool.js');

class FakeBuffer {
  constructor({ size, usage, mapReject = false }) {
    this.size = size;
    this.usage = usage;
    this.mapReject = mapReject;
    this.destroyed = false;
    this.unmapped = false;
  }

  async mapAsync() {
    if (this.mapReject) {
      throw new Error('map failed');
    }
  }

  getMappedRange(_offset = 0, size = this.size) {
    return new ArrayBuffer(size);
  }

  unmap() {
    this.unmapped = true;
  }

  destroy() {
    this.destroyed = true;
  }
}

class FakeQuerySet {
  destroyed = false;

  destroy() {
    this.destroyed = true;
  }
}

function createFakeDevice(options = {}) {
  const createdBuffers = [];
  const createdQuerySets = [];
  const computePasses = [];
  const rejectSubmitted = options.rejectSubmitted === true;
  const rejectMapRead = options.rejectMapRead === true;
  const submitThrows = options.submitThrows === true;
  const throwCreateBufferAt = options.throwCreateBufferAt ?? null;
  const features = new Set(options.features ?? []);
  let createBufferCount = 0;
  let submittedWorkDoneCount = 0;

  const queue = {
    submit() {
      if (submitThrows) {
        throw new Error('submit failed');
      }
    },
    writeBuffer() {},
    onSubmittedWorkDone() {
      submittedWorkDoneCount += 1;
      if (rejectSubmitted) {
        return Promise.reject(new Error('device lost'));
      }
      return Promise.resolve();
    },
  };

  return {
    createdBuffers,
    createdQuerySets,
    computePasses,
    queue,
    features,
    limits: {
      maxStorageBufferBindingSize: 1 << 20,
      maxBufferSize: 1 << 20,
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
    createBindGroup(descriptor = {}) {
      return { descriptor };
    },
    createQuerySet() {
      const querySet = new FakeQuerySet();
      createdQuerySets.push(querySet);
      return querySet;
    },
    createBuffer({ size, usage }) {
      createBufferCount += 1;
      if (throwCreateBufferAt === createBufferCount) {
        throw new Error(`createBuffer failed at ${createBufferCount}`);
      }
      const mapReject = rejectMapRead && (usage & GPUBufferUsage.MAP_READ) !== 0;
      const buffer = new FakeBuffer({ size, usage, mapReject });
      createdBuffers.push(buffer);
      return buffer;
    },
    createCommandEncoder() {
      return {
        beginComputePass(descriptor = {}) {
          const passRecord = {
            label: descriptor.label ?? null,
            timestampWrites: descriptor.timestampWrites,
            ended: false,
            dispatches: [],
          };
          computePasses.push(passRecord);
          return {
            setPipeline(pipeline) {
              passRecord.pipeline = pipeline;
            },
            setBindGroup(index, bindGroup) {
              passRecord.bindGroup = { index, bindGroup };
            },
            dispatchWorkgroups(x, y, z) {
              passRecord.dispatches.push({ type: 'direct', x, y, z });
            },
            dispatchWorkgroupsIndirect(buffer, offset) {
              passRecord.dispatches.push({ type: 'indirect', buffer, offset });
            },
            end() {
              passRecord.ended = true;
            },
          };
        },
        copyBufferToBuffer() {},
        resolveQuerySet() {},
        finish() {
          return {};
        },
      };
    },
    getSubmittedWorkDoneCount() {
      return submittedWorkDoneCount;
    },
  };
}

async function flushMicrotasks() {
  await new Promise((resolve) => setTimeout(resolve, 0));
}

for (const failure of [null, 'queue', 'map', 'capacity']) {
  setRuntimeConfig({ shared: { debug: { profiler: { maxQueries: failure === 'capacity' ? 2 : 8, defaultQueryLimit: 8 } } } });
  const device = createFakeDevice({ features: [FEATURES.TIMESTAMP_QUERY],
    rejectSubmitted: failure === 'queue', rejectMapRead: failure === 'map' });
  setDevice(device, { platformConfig: null });
  const submissions = [];
  device.queue.submit = commands => submissions.push(commands);
  const recorder = new CommandRecorder(device, 'immediate_profile', { profile: true });
  const release = beginImmediateDispatchProfile(device, () => recorder);
  try {
    dispatch(device, { label: 'paired' }, {}, [7, 2, 1]);
    dispatch(device, { label: 'paired' }, {}, [9, 1, 1]);
    assert.equal(submissions.length, 2, 'each original immediate kernel submits once');
    assert.equal(device.getSubmittedWorkDoneCount(), 0, 'no added per-kernel host barrier');
    assert(device.computePasses[0].timestampWrites);
    if (failure !== 'capacity') assert(device.computePasses[1].timestampWrites);
    const complete = async () => {
      await recorder.submitAndWait();
      return recorder.resolveProfileTimings({ requireComplete: true });
    };
    if (failure) await assert.rejects(complete(), failure === 'queue' ? /device lost/ : failure === 'map' ? /map failed/ : /capacity/);
    else assert.deepEqual(await complete(), { 'compute:paired [7,2,1]': 0, 'compute:paired [9,1,1]': 0 });
  } finally { release(); await recorder.abort(); }
  assert(device.createdQuerySets.every(query => query.destroyed), `${failure}: query resources settle`);
  assert(device.createdBuffers.every(buffer => buffer.destroyed), `${failure}: query/readback buffers settle`);
  setDevice(null);
}
resetRuntimeConfig();

for (const queries of [2, 8]) {
  setRuntimeConfig({ shared: { debug: { profiler: { maxQueries: queries, defaultQueryLimit: queries } } } });
  const device = createFakeDevice({ features: [FEATURES.TIMESTAMP_QUERY] });
  setDevice(device, { platformConfig: null });
  const recorder = new CommandRecorder(device, 'decode_attribution', { profile: true });
  recorder.recordDispatch({ label: 'test_pipeline' }, {}, [7, 2, 1], 'projection');
  recorder.recordDispatchIndirect({ label: 'unknown_geometry' }, {}, {}, 0, 'indirect');
  device.createdBuffers[1].getMappedRange = () => BigUint64Array.from([0n, 1_000_000n, 2_000_000n, 5_000_000n]).buffer;
  await recorder.submitAndWait();
  await recorder.resolveProfileTimings();
  const report = recorder.getStats().profile;
  assert.equal(report.status, queries === 2 ? 'incomplete' : 'complete');
  assert.equal(report.computePasses, 2);
  assert.equal(report.measuredPasses, queries === 2 ? 1 : 2);
  assert.equal(report.unmeasuredPasses, queries === 2 ? 1 : 0);
  assert.deepEqual(report.intervals[0], { label: 'projection', count: 1, durationMs: 1,
    dispatch: { kind: 'direct', workgroups: [7, 2, 1], pipelineLabel: 'test_pipeline', pipeline: null } });
  if (queries === 8) {
    assert.equal(report.intervals[1].dispatch.workgroups, null, 'indirect dispatch geometry remains unknown');
    assert.equal(report.intervals[1].durationMs, 3);
  }
  report.intervals[0].dispatch.workgroups[0] = 999;
  assert.equal(recorder.getStats().profile.intervals[0].dispatch.workgroups[0], 7);
  await recorder.resolveProfileTimings();
  assert.equal(recorder.getStats().profile.measuredPasses, queries === 2 ? 1 : 2, 'repeated resolution retains observations');
  assert(device.createdBuffers.every(buffer => buffer.destroyed));
  setDevice(null); resetRuntimeConfig();
}

{
  setRuntimeConfig({ shared: { debug: { profiler: { maxQueries: 8, defaultQueryLimit: 8 } } } });
  const device = createFakeDevice({ features: [FEATURES.TIMESTAMP_QUERY] });
  setDevice(device, { platformConfig: null });
  const recorder = new CommandRecorder(device, 'long_gpu_pass', { profile: true });
  recorder.recordDispatch({}, {}, [1, 1, 1], 'long');
  device.createdBuffers[1].getMappedRange = () => BigUint64Array.from([0n, 61_000_000_000n]).buffer;
  recorder.submit();
  assert.deepEqual(await recorder.resolveProfileTimings({ requireComplete: true }), { long: 61000 },
    'strict observation must not silently drop a valid long GPU duration');
  await recorder.abort();
  setDevice(null); resetRuntimeConfig();
}

{
  const device = createFakeDevice();
  const submissions = [];
  device.queue.submit = buffers => submissions.push(buffers);
  const recorder = new CommandRecorder(device, 'partial_submission');
  const temp = recorder.createTempBuffer(64, GPUBufferUsage.STORAGE);
  let completions = 0;
  recorder.enqueueCompletionTask(() => { completions += 1; });
  recorder.recordDispatch({}, {}, [1, 1, 1], 'prefix');
  recorder.submitPartial();
  assert.equal(submissions.length, 1);
  assert.equal(device.computePasses[0].ended, true);
  assert.equal(device.getSubmittedWorkDoneCount(), 0, 'Prefix submission does not wait or read back.');
  assert.equal(temp.destroyed, false, 'Resources stay live across the submission boundary.');
  assert.equal(completions, 0);
  recorder.recordDispatch({}, {}, [2, 1, 1], 'suffix');
  recorder.submit({ cleanup: 'deferred' });
  assert.equal(submissions.length, 2);
  assert.equal(recorder.getStats().submissionCount, 2);
  assert.equal(recorder.getStats().opCount, 2);
  assert.equal(temp.destroyed, false);
  await recorder.completeDeferredCleanup();
  assert.equal(temp.destroyed, true);
  assert.equal(completions, 1);
  assert.throws(() => recorder.submitPartial(), /Already submitted/);
}

for (const cleanup of ['queue', 'deferred']) {
  const device = createFakeDevice();
  const recorder = new CommandRecorder(device, 'required_validation');
  const temp = recorder.createTempBuffer(64, GPUBufferUsage.STORAGE);
  const failure = Object.assign(new Error('Invalid quantized activation'), { code: 'W8A8_INVALID_INPUT' });
  const order = [];
  recorder.enqueueCompletionTask(() => { throw new Error('Optional diagnostic unavailable'); });
  recorder.enqueueValidationTask(() => {
    assert.equal(temp.destroyed, false);
    order.push('validate');
    throw failure;
  });
  recorder.enqueueValidationTask(() => { order.push('drain'); });
  if (cleanup === 'queue') {
    await assert.rejects(recorder.submitAndWait(), error => error === failure);
  } else {
    recorder.submit({ cleanup });
    await assert.rejects(recorder.completeDeferredCleanup(), error => error === failure);
  }
  assert.deepEqual(order, ['validate', 'drain']);
  assert.equal(temp.destroyed, true, 'Required rejection must still settle owned buffers.');
  await assert.rejects(recorder.completeDeferredCleanup(), error => error === failure);
  assert.deepEqual(order, ['validate', 'drain'], 'Repeated cleanup does not repeat validation.');
  assert.throws(() => recorder.enqueueValidationTask(() => {}), /after submit/);
}

{
  const recorder = new CommandRecorder(createFakeDevice({ rejectSubmitted: true }), 'required_device_loss');
  const temp = recorder.createTempBuffer(64, GPUBufferUsage.STORAGE);
  let validations = 0;
  recorder.enqueueValidationTask(() => { validations += 1; });
  await assert.rejects(recorder.submitAndWait(), /device lost/);
  assert.equal(validations, 0);
  assert.equal(temp.destroyed, true);
}

for (const cleanup of ['queue', 'deferred']) {
  const clock = Object.getOwnPropertyDescriptor(globalThis, 'performance');
  let now = 10;
  Object.defineProperty(globalThis, 'performance', { configurable: true, value: { now: () => now } });
  try {
    const recorder = new CommandRecorder(createFakeDevice(), 'submission_timing');
    recorder.submitPartial();
    now = 30;
    recorder.submit({ cleanup });
    now = 50;
    await recorder.completeDeferredCleanup();
    assert.equal(recorder.getSubmitLatencyMs(), 20,
      'Completion wait starts at the final submission, excluding overlapped host recording.');
  } finally {
    Object.defineProperty(globalThis, 'performance', clock);
  }
}

for (const failure of ['abort', 'device-loss', 'final-submit', 'next-encoder']) {
  const device = createFakeDevice();
  let settleQueue;
  device.queue.onSubmittedWorkDone = () => new Promise((resolve, reject) => {
    settleQueue = failure === 'device-loss' ? () => reject(new Error('device lost')) : resolve;
  });
  const recorder = new CommandRecorder(device, failure);
  const temp = recorder.createTempBuffer(64, GPUBufferUsage.STORAGE);
  let completions = 0;
  recorder.enqueueCompletionTask(() => { completions += 1; });
  recorder.recordDispatch({}, {}, [1, 1, 1], 'prefix');
  if (failure === 'next-encoder') {
    device.createCommandEncoder = () => { throw new Error('encoder unavailable'); };
    assert.throws(() => recorder.submitPartial(), /encoder unavailable/);
  } else {
    recorder.submitPartial();
  }
  if (failure === 'final-submit') {
    device.queue.submit = () => { throw new Error('submit failed'); };
    assert.throws(() => recorder.submit(), /submit failed/);
  }
  const cleanup = recorder.abort();
  assert.equal(temp.destroyed, false, `${failure}: submitted resources cannot be released early.`);
  assert.equal(recorder.getStats().submissionCount, 1);
  assert.equal(recorder.abort(), cleanup, 'Repeated abort shares one cleanup.');
  settleQueue();
  await cleanup;
  assert.equal(temp.destroyed, true);
  assert.equal(completions, 0, 'Aborted results never run success completion tasks.');
  assert.throws(() => recorder.getEncoder(), /after submit/);
}

configurePerfGuards({
  allowGPUReadback: true,
  trackSubmitCount: false,
  trackAllocations: false,
  logExpensiveOps: false,
  strictMode: false,
});

{
  const device = createFakeDevice({ rejectSubmitted: true });
  const recorder = new CommandRecorder(device, 'cleanup_failure');
  const temp = recorder.createTempBuffer(64, GPUBufferUsage.STORAGE, 'temp');

  recorder.submit();
  await flushMicrotasks();

  assert.equal(temp.destroyed, true);
}

{
  const device = createFakeDevice();
  const recorder = new CommandRecorder(device, 'deferred_cleanup');
  const temp = recorder.createTempBuffer(64, GPUBufferUsage.STORAGE, 'temp');

  recorder.submit({ cleanup: 'deferred' });

  assert.equal(temp.destroyed, false);
  assert.equal(device.getSubmittedWorkDoneCount(), 0);

  await recorder.completeDeferredCleanup();

  assert.equal(temp.destroyed, true);
  assert.equal(device.getSubmittedWorkDoneCount(), 0);
  assert.equal(typeof recorder.getSubmitLatencyMs(), 'number');
}

{
  const device = createFakeDevice();
  const recorder = new CommandRecorder(device, 'deferred_completion_task');
  let completed = false;

  recorder.enqueueCompletionTask(async () => {
    completed = true;
  });
  recorder.submit({ cleanup: 'deferred' });

  assert.equal(completed, false);
  await recorder.completeDeferredCleanup();
  assert.equal(completed, true);
  assert.equal(device.getSubmittedWorkDoneCount(), 1);
}

{
  const device = createFakeDevice();
  const recorder = new CommandRecorder(device, 'coalesced_dispatch');
  const pipeline = {};
  const bindGroup = {};
  const indirect = new FakeBuffer({ size: 12, usage: GPUBufferUsage.INDIRECT });

  recorder.recordDispatch(pipeline, bindGroup, [1, 1, 1], 'first');
  recorder.recordDispatch(pipeline, bindGroup, [2, 1, 1], 'second');
  recorder.recordDispatchIndirect(pipeline, bindGroup, indirect, 4, 'third');

  assert.equal(device.computePasses.length, 1);
  assert.equal(device.computePasses[0].ended, false);
  assert.deepEqual(device.computePasses[0].dispatches, [
    { type: 'direct', x: 1, y: 1, z: 1 },
    { type: 'direct', x: 2, y: 1, z: 1 },
    { type: 'indirect', buffer: indirect, offset: 4 },
  ]);
  assert.deepEqual(recorder.getStats().opLabelCounts, {
    first: 1,
    second: 1,
    third: 1,
  });
  assert.equal(recorder.getStats().opCount, 3);
  assert.equal(recorder.getStats().computePassCount, 1);

  recorder.getEncoder();
  assert.equal(device.computePasses[0].ended, true);

  recorder.recordDispatch(pipeline, bindGroup, [3, 1, 1], 'after_copy_boundary');
  assert.equal(device.computePasses.length, 2);
  recorder.submit();

  assert.equal(device.computePasses[1].ended, true);
  assert.equal(recorder.getStats().opCount, 4);
  assert.equal(recorder.getStats().computePassCount, 2);
}

{
  const device = createFakeDevice();
  const recorder = new CommandRecorder(device, 'counts_without_labels', { recordLabels: false });
  const pipeline = {};
  const bindGroup = {};

  recorder.recordDispatch(pipeline, bindGroup, [1, 1, 1], 'first');
  recorder.recordDispatch(pipeline, bindGroup, [2, 1, 1], 'second');

  assert.deepEqual(recorder.getStats().opLabelCounts, {});
  assert.equal(recorder.getStats().opCount, 2);
  assert.equal(recorder.getStats().computePassCount, 1);

  recorder.abort();
}

{
  const device = createFakeDevice();
  const recorder = new CommandRecorder(device, 'without_dispatch_metadata', {
    recordLabels: false,
    recordDispatches: false,
  });
  const pipeline = {};
  const bindGroup = {};

  recorder.recordDispatch(pipeline, bindGroup, [3, 2, 1], 'unretained');

  assert.equal(recorder.getStats().opCount, 1);
  assert.deepEqual(recorder.getStats().dispatches, []);
  assert.deepEqual(device.computePasses[0].dispatches, [
    { type: 'direct', x: 3, y: 2, z: 1 },
  ]);

  recorder.abort();
}

{
  const device = createFakeDevice();
  const recorder = new CommandRecorder(device, 'aggregate_dispatch_metadata', {
    aggregateDispatches: true,
  });
  const pipeline = {};
  const bindGroup = {};
  const indirect = new FakeBuffer({ size: 12, usage: GPUBufferUsage.INDIRECT });

  recorder.recordDispatch(pipeline, bindGroup, [3, 2, 1], 'repeated');
  recorder.recordDispatch(pipeline, bindGroup, [3, 2, 1], 'repeated');
  recorder.recordDispatch(pipeline, bindGroup, [4, 2, 1], 'repeated');
  recorder.recordDispatchIndirect(pipeline, bindGroup, indirect, 0, 'indirect');
  recorder.recordDispatchIndirect(pipeline, bindGroup, indirect, 4, 'indirect');

  assert.deepEqual(recorder.getStats().dispatches, [
    { label: 'repeated', kind: 'direct', workgroups: [3, 2, 1], count: 2 },
    { label: 'repeated', kind: 'direct', workgroups: [4, 2, 1], count: 1 },
    { label: 'indirect', kind: 'indirect', workgroups: null, count: 2 },
  ]);
  assert.equal(recorder.getStats().opCount, 5);

  recorder.abort();
}

{
  setRuntimeConfig({
    shared: {
      debug: {
        profiler: {
          maxQueries: 8,
          defaultQueryLimit: 8,
        },
      },
    },
  });

  const device = createFakeDevice({
    features: [FEATURES.TIMESTAMP_QUERY],
  });
  setDevice(device, { platformConfig: null });
  const recorder = new CommandRecorder(device, 'profile_dispatch', { profile: true });
  const pipeline = {};
  const bindGroup = {};

  recorder.recordDispatch(pipeline, bindGroup, [1, 1, 1], 'first');
  recorder.recordDispatch(pipeline, bindGroup, [2, 1, 1], 'second');

  assert.equal(device.computePasses.length, 2);
  assert.equal(device.computePasses[0].ended, true);
  assert.equal(device.computePasses[1].ended, true);
  assert.equal(recorder.getStats().opCount, 2);
  assert.equal(recorder.getStats().computePassCount, 2);

  recorder.abort();
  resetRuntimeConfig();
  setDevice(null);
}

{
  setRuntimeConfig({
    shared: {
      debug: {
        profiler: {
          maxQueries: 8,
          defaultQueryLimit: 8,
        },
      },
    },
  });

  const device = createFakeDevice({
    features: [FEATURES.TIMESTAMP_QUERY],
  });
  setDevice(device, { platformConfig: null });
  const recorder = new CommandRecorder(device, 'profile_without_counts', {
    profile: true,
    recordLabels: false,
  });
  const pipeline = {};
  const bindGroup = {};

  recorder.recordDispatch(pipeline, bindGroup, [1, 1, 1], 'first');
  recorder.recordDispatch(pipeline, bindGroup, [2, 1, 1], 'second');

  assert.equal(device.computePasses[0].label, 'profile_without_counts_first_1');
  assert.equal(device.computePasses[1].label, 'profile_without_counts_second_2');
  assert.deepEqual(recorder.getStats().opLabelCounts, {});
  assert.equal(recorder.getStats().opCount, 2);

  recorder.abort();
  resetRuntimeConfig();
  setDevice(null);
}

{
  const device = createFakeDevice();
  const recorder = new CommandRecorder(device, 'external_buffer_preserved');
  const external = new FakeBuffer({ size: 64, usage: GPUBufferUsage.STORAGE });

  recorder.trackTemporaryBuffer(external);
  recorder.submit();
  await flushMicrotasks();

  assert.equal(external.destroyed, false);
}

{
  const device = createFakeDevice();
  setDevice(device, { platformConfig: null });
  getBufferPool().configure({ enablePooling: false });

  const recorder = new CommandRecorder(device, 'persistent_pooled_buffer_preserved');
  const persistent = acquireBuffer(64, GPUBufferUsage.STORAGE, 'persistent_weight');
  markPersistentBuffer(persistent);

  recorder.trackTemporaryBuffer(persistent);
  recorder.submit();
  await flushMicrotasks();

  assert.equal(persistent.destroyed, false);
  releaseBuffer(persistent);
  destroyBufferPool();
  setDevice(null);
}

{
  const device = createFakeDevice({ submitThrows: true });
  const recorder = new CommandRecorder(device, 'submit_throw_cleanup');
  const temp = recorder.createTempBuffer(64, GPUBufferUsage.STORAGE, 'temp');

  assert.throws(
    () => recorder.submit(),
    /submit failed/
  );

  assert.equal(temp.destroyed, true);
}

{
  setRuntimeConfig({
    shared: {
      debug: {
        profiler: {
          maxQueries: 8,
          defaultQueryLimit: 8,
        },
      },
    },
  });

  const device = createFakeDevice({
    rejectMapRead: true,
    features: [FEATURES.TIMESTAMP_QUERY],
  });
  setDevice(device, { platformConfig: null });

  const recorder = new CommandRecorder(device, 'profile_cleanup', { profile: true });
  assert.equal(recorder.isProfilingEnabled(), true);

  recorder.beginComputePass('timed_pass').end();
  recorder.submit();

  await assert.rejects(
    () => recorder.resolveProfileTimings(),
    /map failed/
  );

  assert.equal(device.createdQuerySets[0].destroyed, true);
  assert.equal(device.createdBuffers[0].destroyed, true);
  assert.equal(device.createdBuffers[1].destroyed, true);
}

{
  setRuntimeConfig({
    shared: {
      debug: {
        profiler: {
          maxQueries: 8,
          defaultQueryLimit: 8,
        },
      },
    },
  });

  const device = createFakeDevice({
    throwCreateBufferAt: 2,
    features: [FEATURES.TIMESTAMP_QUERY],
  });
  setDevice(device, { platformConfig: null });

  const recorder = new CommandRecorder(device, 'profile_init_cleanup', { profile: true });
  assert.equal(recorder.isProfilingEnabled(), false);
  assert.equal(device.createdQuerySets[0].destroyed, true);
  assert.equal(device.createdBuffers[0].destroyed, true);
}

resetUniformCache();
destroyBufferPool();
resetRuntimeConfig();
setDevice(null);
console.log('command-recorder-cleanup.test: ok');

// Phase attribution uses explicit recorder scopes, even when labels overlap.
for (const groupByPhase of [true, false]) {
  setRuntimeConfig({ shared: { debug: { profiler: { maxQueries: 8, defaultQueryLimit: 8 } } } });
  const device = createFakeDevice({ features: [FEATURES.TIMESTAMP_QUERY] });
  setDevice(device, { platformConfig: null });
  const recorder = new CommandRecorder(device, 'phase_profile', { profile: true, profilePhase: 'prefill' });
  recorder.recordDispatch({}, {}, [1, 1, 1], 'projection');
  recorder.setProfilePhase('decode');
  recorder.recordDispatchIndirect({}, {}, {}, 0, 'projection');
  recorder.setProfilePhase(null);
  recorder.beginComputePass('sampling').end();
  device.createdBuffers[1].getMappedRange = () => BigUint64Array.from([
    0n, 2_000_000n, 3_000_000n, 8_000_000n, 9_000_000n, 10_000_000n,
  ]).buffer;
  recorder.submit();
  assert.throws(() => recorder.setProfilePhase('decode'), /after submit/);
  assert.deepEqual(await recorder.resolveProfileTimings({ requireComplete: true, groupByPhase }),
    groupByPhase ? { prefill: { projection: 2 }, decode: { projection: 5 }, unattributed: { sampling: 1 } }
      : { projection: 7, sampling: 1 });
  assert.equal(recorder.getStats().profiling.timestampedPassCount, 3, 'coverage survives timestamp cleanup');
  assert.equal(recorder.getStats().profiling.timingClass, 'instrumented-diagnostic');
  setDevice(null); resetRuntimeConfig();
}
{
  const device = createFakeDevice();
  const recorder = new CommandRecorder(device, 'ordinary');
  recorder.recordDispatch({}, {}, [1, 1, 1]);
  recorder.setProfilePhase('decode');
  recorder.recordDispatch({}, {}, [1, 1, 1]);
  assert.equal(device.computePasses.length, 1, 'observation phase cannot split ordinary coalesced passes');
  assert.equal(recorder.getStats().profiling.timingClass, 'ordinary-request');
  assert.throws(() => recorder.setProfilePhase('guessed'), /profilePhase/);
  recorder.abort();
}

{
  setRuntimeConfig({ shared: { debug: { profiler: { maxQueries: 1, defaultQueryLimit: 8 } } } });
  const device = createFakeDevice({ features: [FEATURES.TIMESTAMP_QUERY] });
  setDevice(device, { platformConfig: null });
  const recorder = new CommandRecorder(device, 'no_complete_pair', { profile: true, profilePhase: 'decode' });
  recorder.recordDispatch({}, {}, [1, 1, 1]);
  recorder.submit();
  await assert.rejects(recorder.resolveProfileTimings({ groupByPhase: true, requireComplete: true }), /capacity/);
  assert.equal(recorder.getStats().profiling.untimestampedPassCount, 1);
  assert(device.createdBuffers.every(buffer => buffer.destroyed));
  setDevice(null); resetRuntimeConfig();
}
{
  const device = createFakeDevice();
  setDevice(device, { platformConfig: null });
  const recorder = new CommandRecorder(device, 'unsupported_timestamp', { profile: true });
  assert.equal(recorder.getStats().profiling.enabled, false);
  assert.equal(recorder.getStats().profiling.timingClass, 'instrumented-diagnostic',
    'a requested diagnostic without timestamps must never become ordinary timing evidence');
  recorder.abort(); setDevice(null);
}
{ // Retired buffers return to the pool in the middle of a recording, once their submission has finished.
  const device = createFakeDevice();
  setDevice(device, { platformConfig: null });
  const recorder = new CommandRecorder(device, 'retired_buffers');
  const first = acquireBuffer(4096, undefined, 'first');
  const kept = acquireBuffer(4096, undefined, 'kept');
  recorder.trackTemporaryBuffer(kept);
  recorder.retireBuffer(first);
  recorder.reclaimRetiredBuffers();
  assert.notEqual(acquireBuffer(4096, undefined, 'early'), first, 'a buffer of unsubmitted commands is not reused');

  recorder.submitPartial();
  const late = acquireBuffer(4096, undefined, 'late');
  recorder.retireBuffer(late);
  await device.queue.onSubmittedWorkDone();
  recorder.reclaimRetiredBuffers();
  assert.equal(acquireBuffer(4096, undefined, 'reused'), first, 'a finished retired buffer is reused');
  recorder.trackTemporaryBuffer(first);

  recorder.submit();
  await recorder.completeDeferredCleanup();
  await device.queue.onSubmittedWorkDone();
  const returned = new Set([acquireBuffer(4096), acquireBuffer(4096), acquireBuffer(4096)]);
  for (const buffer of [first, kept, late]) assert(returned.has(buffer), 'the final cleanup returns every tracked buffer once');
  setDevice(null);
}

// One query set holds a limited number of passes; the recorder adds sets until maxQueries.
for (const [passes, maxQueries, throwCreateBufferAt, measured, sets] of [
  [5, 16, null, 5, 3], [4, 16, null, 4, 2], [5, 6, null, 3, 2], [5, 5, null, 2, 1], [3, 16, 4, 2, 2],
]) {
  setRuntimeConfig({ shared: { debug: { profiler: { maxQueries, defaultQueryLimit: 8 } } } });
  const device = createFakeDevice({ features: [FEATURES.TIMESTAMP_QUERY], throwCreateBufferAt });
  device.limits.maxQuerySetSize = 4;
  setDevice(device, { platformConfig: null });
  const recorder = new CommandRecorder(device, 'several_query_sets', { profile: true });
  for (let i = 0; i < passes; i++) recorder.recordDispatch({}, {}, [1, 1, 1], `pass_${i}`);
  const label = `${passes} passes, maxQueries ${maxQueries}, failure at buffer ${throwCreateBufferAt}`;
  assert.equal(device.createdQuerySets.length, sets, label);
  const timed = device.computePasses.filter(pass => pass.timestampWrites);
  assert.equal(timed.length, measured, label);
  timed.forEach(({ timestampWrites: writes }, i) => {
    assert.equal(writes.querySet, device.createdQuerySets[Math.floor(i / 2)], label);
    assert.deepEqual([writes.beginningOfPassWriteIndex, writes.endOfPassWriteIndex], [i % 2 * 2, i % 2 * 2 + 1], label);
  });
  // Set b holds passes 2b and 2b+1; pass i lasts i+1 ms.
  device.createdBuffers.forEach((buffer, i) => {
    const first = Math.floor(i / 2) * 2;
    buffer.getMappedRange = () => BigUint64Array.from([0n, BigInt(first + 1) * 1_000_000n, 0n, BigInt(first + 2) * 1_000_000n]).buffer;
  });
  recorder.submit();
  const { profiling } = recorder.getStats();
  assert.deepEqual([profiling.timestampedPassCount, profiling.untimestampedPassCount], [measured, passes - measured], label);
  if (measured === passes) {
    assert.deepEqual(await recorder.resolveProfileTimings({ requireComplete: true }),
      Object.fromEntries(Array.from({ length: passes }, (_, i) => [`pass_${i}`, i + 1])), label);
  } else await assert.rejects(recorder.resolveProfileTimings({ requireComplete: true }), /capacity/, label);
  assert(device.createdQuerySets.every(query => query.destroyed), label);
  assert(device.createdBuffers.every(buffer => buffer.destroyed), label);
  setDevice(null); resetRuntimeConfig();
}
