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
const {
  destroyBufferPool,
  getBufferPool,
  releaseBuffer,
} = await import('../../src/memory/buffer-pool.js');
const { clearPipelineCaches } = await import('../../src/gpu/kernels/pipeline-cache.js');
const { clearShaderCaches } = await import('../../src/gpu/kernels/shader-cache.js');
const { runDiffusionGemmaCanvasStats } = await import('../../src/gpu/kernels/diffusion-gemma-sampling.js');

class FakeBuffer {
  constructor({ label = '', size, usage }) {
    this.label = label;
    this.size = size;
    this.usage = usage;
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
  throwOnStorageBufferAt = null,
  throwOnUniformBufferAt = null,
  throwOnWriteBufferAt = null,
  throwOnPipeline = false,
  throwOnCreateBindGroup = false,
  throwOnCreateCommandEncoder = false,
  throwOnQueueSubmit = false,
} = {}) {
  const uniformBuffers = [];
  let storageBufferCount = 0;
  let uniformBufferCount = 0;
  let writeBufferCount = 0;

  return {
    uniformBuffers,
    lost: new Promise(() => {}),
    features: new Set(['shader-f16', 'subgroups']),
    limits: {
      maxStorageBufferBindingSize: 1 << 24,
      maxBufferSize: 1 << 24,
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
        if (throwOnQueueSubmit) {
          throw new Error('queue.submit failed');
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
      if ((usage & GPUBufferUsage.STORAGE) !== 0) {
        storageBufferCount += 1;
        if (storageBufferCount === throwOnStorageBufferAt) {
          throw new Error(`storage createBuffer failed at ${storageBufferCount}`);
        }
      }
      if ((usage & GPUBufferUsage.UNIFORM) !== 0) {
        uniformBufferCount += 1;
        if (uniformBufferCount === throwOnUniformBufferAt) {
          throw new Error(`uniform createBuffer failed at ${uniformBufferCount}`);
        }
      }
      const buffer = new FakeBuffer({ label, size, usage });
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
      if (throwOnPipeline) {
        throw new Error('createComputePipelineAsync failed');
      }
      return {
        label: descriptor.label,
        getBindGroupLayout() {
          return {};
        },
      };
    },
    createBindGroup(descriptor) {
      if (throwOnCreateBindGroup) {
        throw new Error('createBindGroup failed');
      }
      return descriptor;
    },
    createCommandEncoder() {
      if (throwOnCreateCommandEncoder) {
        throw new Error('createCommandEncoder failed');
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
}

function resetRuntime(device = null) {
  destroyBufferPool();
  clearPipelineCaches();
  clearShaderCaches();
  setDevice(device, device ? {
    platformConfig: null,
    capabilities: { hasF16: true, hasSubgroups: true },
  } : { platformConfig: null });
  if (device) {
    getBufferPool().configure({ enablePooling: false });
  }
}

function makeLogits() {
  return new FakeBuffer({ label: 'logits', size: 4 * 8 * 4, usage: GPUBufferUsage.STORAGE });
}

function baseOptions(overrides = {}) {
  return {
    canvasLength: 4,
    vocabSize: 8,
    temperature: 0.8,
    padTokenId: 0,
    logitSoftcap: 0,
    uniformDraws: new Float32Array([0.1, 0.2, 0.3, 0.4]),
    ...overrides,
  };
}

const unhandledRejections = [];
const onUnhandledRejection = (reason) => {
  unhandledRejections.push(reason);
};
process.on('unhandledRejection', onUnhandledRejection);

try {
  // 1. Success path: uniform buffer stays alive until onSubmittedWorkDone resolves, then is destroyed;
  //    drawsBuffer is released; caller-owned output buffers remain live until caller releases them.
  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
    resetRuntime(device);
    const result = await runDiffusionGemmaCanvasStats(makeLogits(), baseOptions());

    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      false,
      'uniformBuffer must stay alive while onSubmittedWorkDone is pending'
    );
    assert.equal(result.argmaxBuffer.destroyed, false);
    assert.equal(result.entropyBuffer.destroyed, false);
    assert.equal(result.sampledBuffer.destroyed, false);
    assert.equal(getBufferPool().getStats().activeBuffers, 3, 'drawsBuffer must be released while 3 outputs remain live');

    done.resolve();
    await flushMicrotasks();
    assert.equal(
      device.uniformBuffers[0].destroyed,
      true,
      'uniformBuffer must be destroyed after onSubmittedWorkDone resolves'
    );
    assert.equal(result.argmaxBuffer.destroyed, false);
    assert.equal(result.entropyBuffer.destroyed, false);
    assert.equal(result.sampledBuffer.destroyed, false);

    releaseBuffer(result.argmaxBuffer);
    releaseBuffer(result.entropyBuffer);
    releaseBuffer(result.sampledBuffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 2. Success path with rejecting onSubmittedWorkDone: uniform is still destroyed cleanly.
  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
    resetRuntime(device);
    const result = await runDiffusionGemmaCanvasStats(makeLogits(), baseOptions());
    assert.equal(device.uniformBuffers[0].destroyed, false);

    done.reject(new Error('device lost during submit'));
    await flushMicrotasks();
    assert.equal(
      device.uniformBuffers[0].destroyed,
      true,
      'uniformBuffer must be destroyed when onSubmittedWorkDone rejects'
    );
    assert.equal(unhandledRejections.length, 0);

    releaseBuffer(result.argmaxBuffer);
    releaseBuffer(result.entropyBuffer);
    releaseBuffer(result.sampledBuffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 3. Multi-acquire throws (2nd & 3rd acquireBuffer) must release earlier acquired buffers.
  for (const throwAt of [2, 3]) {
    const device = createFakeDevice({ throwOnStorageBufferAt: throwAt });
    resetRuntime(device);
    await assert.rejects(
      () => runDiffusionGemmaCanvasStats(makeLogits(), baseOptions()),
      new RegExp(`storage createBuffer failed at ${throwAt}`)
    );
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      `acquireBuffer #${throwAt} throw must release earlier acquired output buffers`
    );
    assert.equal(device.uniformBuffers.length, 0);
    resetRuntime();
  }

  // 4. Caller-provided buffers must stay untouched on failure while kernel-acquired ones are released.
  {
    const device = createFakeDevice({ throwOnStorageBufferAt: 2 });
    resetRuntime(device);
    const callerArgmax = new FakeBuffer({ label: 'caller_argmax', size: 16, usage: GPUBufferUsage.STORAGE });
    await assert.rejects(
      () => runDiffusionGemmaCanvasStats(makeLogits(), baseOptions({ argmaxBuffer: callerArgmax })),
      /storage createBuffer failed at 2/
    );
    assert.equal(callerArgmax.destroyed, false, 'caller-provided argmaxBuffer must stay intact');
    assert.equal(getBufferPool().getStats().activeBuffers, 0, 'kernel-acquired entropyBuffer must be released');
    resetRuntime();
  }

  {
    const device = createFakeDevice();
    resetRuntime(device);
    const tinyArgmax = new FakeBuffer({ label: 'tiny_argmax', size: 4, usage: GPUBufferUsage.STORAGE });
    await assert.rejects(
      () => runDiffusionGemmaCanvasStats(makeLogits(), baseOptions({ argmaxBuffer: tinyArgmax })),
      /argmaxBuffer is too small/
    );
    assert.equal(tinyArgmax.destroyed, false, 'caller-provided too-small argmaxBuffer must stay intact');
    assert.equal(getBufferPool().getStats().activeBuffers, 0, 'kernel-acquired buffers must be released on size error');
    resetRuntime();
  }

  // 5. Pre-dispatch failures with never-resolving onSubmittedWorkDone prove immediate uniform destroy
  //    and rollback of all kernel-owned buffers.
  {
    const neverDone = () => new Promise(() => {});
    for (const [label, opts, pattern, expectUniformCount] of [
      ['pipeline_throw', { throwOnPipeline: true }, /createComputePipelineAsync failed/, 0],
      ['uniform_create_throw', { throwOnUniformBufferAt: 1 }, /uniform createBuffer failed at 1/, 0],
      ['uniform_write_throw', { throwOnWriteBufferAt: 1 }, /writeBuffer failed at 1/, 1],
      ['draws_acquire_throw', { throwOnStorageBufferAt: 4 }, /storage createBuffer failed at 4/, 1],
      ['draws_upload_throw', { throwOnWriteBufferAt: 2 }, /writeBuffer failed at 2/, 1],
      ['bindgroup_throw', { throwOnCreateBindGroup: true }, /createBindGroup failed/, 1],
    ]) {
      const device = createFakeDevice({ onSubmittedWorkDone: neverDone, ...opts });
      resetRuntime(device);
      await assert.rejects(
        () => runDiffusionGemmaCanvasStats(makeLogits(), baseOptions()),
        pattern
      );
      assert.equal(
        getBufferPool().getStats().activeBuffers,
        0,
        `${label}: all kernel-owned buffers must be released`
      );
      assert.equal(device.uniformBuffers.length, expectUniformCount, `${label}: uniform creation count`);
      for (const uniform of device.uniformBuffers) {
        assert.equal(
          uniform.destroyed,
          true,
          `${label}: pre-dispatch uniformBuffer must be destroyed immediately`
        );
      }
      resetRuntime();
    }
  }

  // 6. Dispatch failures (createCommandEncoder / queue.submit): release kernel-owned buffers
  //    and destroy uniform via destroyAfterSubmit once queue settles.
  for (const [label, opts, pattern] of [
    ['command_encoder_throw', { throwOnCreateCommandEncoder: true }, /createCommandEncoder failed/],
    ['queue_submit_throw', { throwOnQueueSubmit: true }, /queue\.submit failed/],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    await assert.rejects(
      () => runDiffusionGemmaCanvasStats(makeLogits(), baseOptions()),
      pattern
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: owned buffers must be released`);
    await flushMicrotasks();
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, true, `${label}: uniformBuffer must be destroyed`);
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

console.log('diffusion-gemma-sampling-cleanup.test: ok');
