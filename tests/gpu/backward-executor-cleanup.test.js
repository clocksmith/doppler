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

globalThis.GPUShaderStage = {
  COMPUTE: 0x2,
};

const { setDevice } = await import('../../src/gpu/device.js');
const { CommandRecorder } = await import('../../src/gpu/command-recorder.js');
const { createTensor } = await import('../../src/gpu/tensor.js');
const { getUniformCache, releaseUniformBuffer, resetUniformCache } = await import('../../src/gpu/uniform-cache.js');
const { getRuntimeConfig } = await import('../../src/config/runtime.js');
const {
  destroyBufferPool,
  getBufferPool,
  releaseBuffer,
} = await import('../../src/memory/buffer-pool.js');
const { clearPipelineCaches } = await import('../../src/gpu/kernels/pipeline-cache.js');
const { clearShaderCaches } = await import('../../src/gpu/kernels/shader-cache.js');
const {
  runBackwardKernel,
  recordBackwardKernel,
  createBackwardKernel,
  createElementwiseBackwardKernel,
} = await import('../../src/gpu/kernels/backward/executor.js');

class FakeBuffer {
  constructor({ label = '', size, usage, device = null }) {
    this.label = label;
    this.size = size;
    this.usage = usage;
    this.device = device;
    this.destroyed = false;
  }

  destroy() {
    this.destroyed = true;
  }
}

const ORIGINAL_GPU_BUFFER = globalThis.GPUBuffer;
globalThis.GPUBuffer = FakeBuffer;

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function flushMicrotasks() {
  return new Promise((resolve) => setImmediate(resolve));
}

function createFakeDevice({
  onSubmittedWorkDone = () => Promise.resolve(),
  throwOnUniformBufferAt = null,
  throwOnWriteBufferAt = null,
  throwOnPipelineAt = null,
  throwOnBindGroupAt = null,
  throwOnCommandEncoderAt = null,
  throwOnQueueSubmitAt = null,
} = {}) {
  const uniformBuffers = [];
  let uniformBufferCount = 0;
  let writeBufferCount = 0;
  let pipelineCount = 0;
  let bindGroupCount = 0;
  let encoderCount = 0;
  let submitCount = 0;

  const device = {
    uniformBuffers,
    lost: new Promise(() => {}),
    features: new Set(),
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
    },
    queue: {
      submit() {
        submitCount += 1;
        if (submitCount === throwOnQueueSubmitAt) {
          throw new Error(`queue.submit failed at ${submitCount}`);
        }
      },
      writeBuffer() {
        writeBufferCount += 1;
        if (writeBufferCount === throwOnWriteBufferAt) {
          throw new Error(`writeBuffer failed at ${writeBufferCount}`);
        }
      },
      onSubmittedWorkDone,
    },
    createBuffer({ label = '', size, usage }) {
      if ((usage & GPUBufferUsage.UNIFORM) !== 0) {
        uniformBufferCount += 1;
        if (uniformBufferCount === throwOnUniformBufferAt) {
          throw new Error(`uniform createBuffer failed at ${uniformBufferCount}`);
        }
      }
      const buffer = new FakeBuffer({ label, size, usage, device });
      if ((usage & GPUBufferUsage.UNIFORM) !== 0) {
        uniformBuffers.push(buffer);
      }
      return buffer;
    },
    createBindGroupLayout(descriptor) {
      return { ...descriptor };
    },
    createPipelineLayout(descriptor) {
      return { ...descriptor };
    },
    createShaderModule(descriptor) {
      return {
        ...descriptor,
        async getCompilationInfo() {
          return { messages: [] };
        },
      };
    },
    async createComputePipelineAsync(descriptor) {
      pipelineCount += 1;
      if (pipelineCount === throwOnPipelineAt) {
        throw new Error(`createComputePipelineAsync failed at ${pipelineCount}`);
      }
      return {
        label: descriptor.label,
        getBindGroupLayout() {
          return {};
        },
      };
    },
    createBindGroup(descriptor) {
      bindGroupCount += 1;
      if (bindGroupCount === throwOnBindGroupAt) {
        throw new Error(`createBindGroup failed at ${bindGroupCount}`);
      }
      return descriptor;
    },
    createCommandEncoder() {
      encoderCount += 1;
      if (encoderCount === throwOnCommandEncoderAt) {
        throw new Error(`createCommandEncoder failed at ${encoderCount}`);
      }
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        finish() {
          return {};
        },
      };
    },
    destroy() {},
  };
  return device;
}

function resetRuntime(device = null) {
  destroyBufferPool();
  clearPipelineCaches();
  clearShaderCaches();
  setDevice(device, { platformConfig: null });
  if (device) {
    resetUniformCache(device);
    getBufferPool().configure({ enablePooling: false });
  }
}

function makeTensor(count, label, device = null) {
  return createTensor(
    new FakeBuffer({ label, size: count * 4, usage: GPUBufferUsage.STORAGE, device }),
    'f32',
    [count],
    label
  );
}

const unhandledRejections = [];
const onUnhandledRejection = (reason) => {
  unhandledRejections.push(reason);
};
process.on('unhandledRejection', onUnhandledRejection);

try {
  // 1. runBackwardKernel: failure releases cached uniform via releaseUniformBuffer (NOT .destroy())
  //    and releases kernel-acquired outputBuf while preserving caller-provided outputBuffer.
  {
    const device = createFakeDevice({ throwOnBindGroupAt: 1 });
    resetRuntime(device);
    const cache = getUniformCache(device);
    const maxEntries = getRuntimeConfig().shared.gpuCache.uniformCacheMaxEntries;

    await assert.rejects(
      () => runBackwardKernel(
        'gelu_backward',
        makeTensor(4, 'input', device),
        makeTensor(4, 'grad_out', device),
        16,
        (view, count) => { view.setUint32(0, count, true); },
        { count: 4 }
      ),
      /createBindGroup failed at 1/
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0, 'runBackwardKernel must release outputBuf on failure');
    assert.equal(device.uniformBuffers.length, 1);
    const failedUniform = device.uniformBuffers[0];
    assert.equal(
      failedUniform.destroyed,
      false,
      'runBackwardKernel must release cached uniform via releaseUniformBuffer, never .destroy()'
    );
    assert.equal(cache.isCached(failedUniform), true);

    // Confirm failedUniform refCount dropped to 0 (eligible for LRU eviction ahead of a newer refCount=0 entry).
    const t0 = performance.now();
    while (performance.now() <= t0) {}
    const newerReleased = cache.getOrCreate(Uint32Array.of(999999, 0, 0, 0).buffer, 'newer_released');
    releaseUniformBuffer(newerReleased);
    for (let i = 2; i < maxEntries + 1; i += 1) {
      cache.getOrCreate(Uint32Array.of(i + 1000, i, 0, 0).buffer, `filler_${i}`);
    }
    assert.equal(
      cache.isCached(failedUniform),
      false,
      'runBackwardKernel failure must drop cached uniform refCount to 0 so LRU evicts it first'
    );
    assert.equal(cache.isCached(newerReleased), true);
    resetRuntime();
  }

  {
    const device = createFakeDevice({ throwOnUniformBufferAt: 1 });
    resetRuntime(device);
    await assert.rejects(
      () => runBackwardKernel(
        'gelu_backward',
        makeTensor(4, 'input', device),
        makeTensor(4, 'grad_out', device),
        16,
        (view, count) => { view.setUint32(0, count, true); },
        { count: 4 }
      ),
      /uniform createBuffer failed at 1/
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0, 'runBackwardKernel uniform throw must release outputBuf');
    resetRuntime();
  }

  {
    const device = createFakeDevice({ throwOnBindGroupAt: 1 });
    resetRuntime(device);
    const callerOut = new FakeBuffer({ label: 'caller_out', size: 16, usage: GPUBufferUsage.STORAGE, device });
    await assert.rejects(
      () => runBackwardKernel(
        'gelu_backward',
        makeTensor(4, 'input', device),
        makeTensor(4, 'grad_out', device),
        16,
        (view, count) => { view.setUint32(0, count, true); },
        { count: 4, outputBuffer: callerOut }
      ),
      /createBindGroup failed at 1/
    );
    assert.equal(callerOut.destroyed, false, 'runBackwardKernel must keep caller-provided outputBuffer intact');
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 2. recordBackwardKernel: failure tracks kernel-acquired outputBuf on recorder, preserves caller outputBuffer,
  //    and leaves recorder-owned uniform untouched.
  {
    const device = createFakeDevice({ throwOnBindGroupAt: 1 });
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'record_bwd_fail');
    await assert.rejects(
      () => recordBackwardKernel(
        recorder,
        'gelu_backward',
        makeTensor(4, 'input', device),
        makeTensor(4, 'grad_out', device),
        16,
        (view, count) => { view.setUint32(0, count, true); },
        { count: 4 }
      ),
      /createBindGroup failed at 1/
    );
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      1,
      'recordBackwardKernel failure must keep outputBuf active until recorder aborts or submits'
    );
    assert.equal(recorder.getStats().pooledBufferCount, 1);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, false);
    recorder.abort();
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  {
    const device = createFakeDevice({ throwOnBindGroupAt: 1 });
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'record_bwd_caller');
    const callerOut = new FakeBuffer({ label: 'caller_rec_out', size: 16, usage: GPUBufferUsage.STORAGE, device });
    await assert.rejects(
      () => recordBackwardKernel(
        recorder,
        'gelu_backward',
        makeTensor(4, 'input', device),
        makeTensor(4, 'grad_out', device),
        16,
        (view, count) => { view.setUint32(0, count, true); },
        { count: 4, outputBuffer: callerOut }
      ),
      /createBindGroup failed at 1/
    );
    assert.equal(callerOut.destroyed, false);
    assert.equal(recorder.getStats().pooledBufferCount, 0);
    recorder.abort();
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 3. createBackwardKernel (both buffer.device and getDevice: true modes):
  //    validate runs before acquireBuffer; pre-dispatch failure destroys uncached uniform immediately;
  //    dispatch/success defers destroy via destroyAfterSubmit; record tracks outputBuf on recorder.
  const customKernel = createBackwardKernel('gelu_backward', {
    uniformSize: 16,
    writeUniforms: (view, opts) => { view.setUint32(0, opts.count, true); },
    calcWorkgroups: (opts) => Math.ceil(opts.count / 256),
    outputBytes: (opts) => opts.count * 4,
    outputShape: (opts) => [opts.count],
    validate: (opts) => {
      if (!opts.count || opts.count <= 0) {
        throw new Error('custom validate rejected count');
      }
    },
    getDevice: false,
  });

  // validate throws before acquireBuffer
  {
    const device = createFakeDevice();
    resetRuntime(device);
    await assert.rejects(
      () => customKernel.run(makeTensor(4, 'x', device), makeTensor(4, 'dy', device), { count: 0 }),
      /custom validate rejected count/
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    assert.equal(device.uniformBuffers.length, 0);
    resetRuntime();
  }

  // success & rejecting onSubmittedWorkDone defer uncached uniform destroy via destroyAfterSubmit
  for (const shouldReject of [false, true]) {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
    resetRuntime(device);
    const out = await customKernel.run(makeTensor(4, 'x', device), makeTensor(4, 'dy', device), { count: 4 });
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      false,
      'createBackwardKernel.run uniformBuffer must stay alive while onSubmittedWorkDone is pending'
    );
    assert.equal(out.buffer.destroyed, false);
    assert.equal(getBufferPool().getStats().activeBuffers, 1);

    if (shouldReject) {
      done.reject(new Error('device lost during submit'));
    } else {
      done.resolve();
    }
    await flushMicrotasks();
    assert.equal(device.uniformBuffers[0].destroyed, true);
    assert.equal(unhandledRejections.length, 0);
    releaseBuffer(out.buffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // pre-dispatch failures with never-resolving onSubmittedWorkDone destroy uniform immediately
  {
    const neverDone = () => new Promise(() => {});
    for (const [label, devOpts, pattern, expectUniform] of [
      ['pipeline_throw', { throwOnPipelineAt: 1 }, /createComputePipelineAsync failed at 1/, 0],
      ['uniform_create_throw', { throwOnUniformBufferAt: 1 }, /uniform createBuffer failed at 1/, 0],
      ['uniform_write_throw', { throwOnWriteBufferAt: 1 }, /writeBuffer failed at 1/, 1],
      ['bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, 1],
    ]) {
      const device = createFakeDevice({ onSubmittedWorkDone: neverDone, ...devOpts });
      resetRuntime(device);
      await assert.rejects(
        () => customKernel.run(makeTensor(4, 'x', device), makeTensor(4, 'dy', device), { count: 4 }),
        pattern
      );
      assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: outputBuf must be released`);
      assert.equal(device.uniformBuffers.length, expectUniform);
      for (const uniform of device.uniformBuffers) {
        assert.equal(uniform.destroyed, true, `${label}: pre-dispatch uniform must be destroyed immediately`);
      }
      resetRuntime();
    }
  }

  // dispatch failures defer uniform destroy via destroyAfterSubmit and release outputBuf
  for (const [label, devOpts, pattern] of [
    ['encoder_throw', { throwOnCommandEncoderAt: 1 }, /createCommandEncoder failed at 1/],
    ['submit_throw', { throwOnQueueSubmitAt: 1 }, /queue\.submit failed at 1/],
  ]) {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise, ...devOpts });
    resetRuntime(device);
    await assert.rejects(
      () => customKernel.run(makeTensor(4, 'x', device), makeTensor(4, 'dy', device), { count: 4 }),
      pattern
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: outputBuf must be released`);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, false, `${label}: uniform must stay alive until queue settles`);
    done.resolve();
    await flushMicrotasks();
    assert.equal(device.uniformBuffers[0].destroyed, true, `${label}: uniform must be destroyed after queue settles`);
    resetRuntime();
  }

  // createBackwardKernel.record tracks outputBuf on recorder and preserves recorder-owned uniform
  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise, throwOnBindGroupAt: 1 });
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'custom_rec_submit');
    await assert.rejects(
      () => customKernel.record(recorder, makeTensor(4, 'x', device), makeTensor(4, 'dy', device), { count: 4 }),
      /createBindGroup failed at 1/
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 1);
    assert.equal(recorder.getStats().pooledBufferCount, 1);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, false);

    recorder.submit();
    assert.equal(getBufferPool().getStats().activeBuffers, 1);
    done.resolve();
    await flushMicrotasks();
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 4. createElementwiseBackwardKernel (uses getDevice: true): run & record cleanup + caller buffer preservation.
  const siluBackward = createElementwiseBackwardKernel('silu_backward');
  {
    const neverDone = () => new Promise(() => {});
    const device = createFakeDevice({ onSubmittedWorkDone: neverDone, throwOnBindGroupAt: 1 });
    resetRuntime(device);
    await assert.rejects(
      () => siluBackward.run(makeTensor(4, 'x'), makeTensor(4, 'dy')),
      /createBindGroup failed at 1/
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, true);
    resetRuntime();
  }

  {
    const device = createFakeDevice({ throwOnBindGroupAt: 1 });
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'elem_rec_fail');
    const callerOut = new FakeBuffer({ label: 'elem_caller_out', size: 16, usage: GPUBufferUsage.STORAGE });
    await assert.rejects(
      () => siluBackward.record(recorder, makeTensor(4, 'x'), makeTensor(4, 'dy'), { outputBuffer: callerOut }),
      /createBindGroup failed at 1/
    );
    assert.equal(callerOut.destroyed, false);
    assert.equal(recorder.getStats().pooledBufferCount, 0);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, false);
    recorder.abort();
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  assert.equal(unhandledRejections.length, 0);
} finally {
  process.off('unhandledRejection', onUnhandledRejection);
  resetRuntime();
  if (ORIGINAL_GPU_BUFFER === undefined) {
    delete globalThis.GPUBuffer;
  } else {
    globalThis.GPUBuffer = ORIGINAL_GPU_BUFFER;
  }
}

console.log('backward-executor-cleanup.test: ok');
