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
const { createTensor } = await import('../../src/gpu/tensor.js');
const { createWeightBuffer } = await import('../../src/gpu/weight-buffer.js');
const {
  destroyBufferPool,
  getBufferPool,
  releaseBuffer,
} = await import('../../src/memory/buffer-pool.js');
const { clearPipelineCaches } = await import('../../src/gpu/kernels/pipeline-cache.js');
const { clearShaderCaches } = await import('../../src/gpu/kernels/shader-cache.js');
const { runLmHeadSelectLogitsF16 } = await import('../../src/gpu/kernels/lm-head-select-logits.js');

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
  throwOnWriteBufferAt = null,
  throwOnPipeline = false,
  throwOnCreateBindGroup = false,
  throwOnCreateCommandEncoder = false,
  throwOnQueueSubmit = false,
} = {}) {
  const uniformBuffers = [];
  let storageBufferCount = 0;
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

function makeInputs() {
  const inputTensor = createTensor(
    new FakeBuffer({ label: 'hidden_f32', size: 16 * 4, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [1, 16],
    'hidden_f32'
  );
  const lmHead = createWeightBuffer(
    new FakeBuffer({ label: 'lm_head_f16', size: 8 * 16 * 2, usage: GPUBufferUsage.STORAGE }),
    'f16',
    'row',
    [8, 16],
    'lm_head_f16'
  );
  return { inputTensor, lmHead };
}

function callKernel(device, inputTensor, lmHead) {
  return runLmHeadSelectLogitsF16(inputTensor, lmHead, {
    device,
    hiddenSize: 16,
    vocabSize: 8,
    tokenIds: [1, 3, 5],
    hiddenOffset: 0,
    logitSoftcap: 0,
  });
}

const unhandledRejections = [];
const onUnhandledRejection = (reason) => {
  unhandledRejections.push(reason);
};
process.on('unhandledRejection', onUnhandledRejection);

try {
  // 1. Success path: uniform buffer stays alive until onSubmittedWorkDone resolves, then is destroyed;
  //    caller-owned tokenIdBuffer and outputBuffer stay live until caller releases them.
  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
    resetRuntime(device);
    const { inputTensor, lmHead } = makeInputs();
    const result = await callKernel(device, inputTensor, lmHead);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      false,
      'uniformBuffer must stay alive while onSubmittedWorkDone is pending'
    );
    assert.equal(result.outputBuffer.destroyed, false);
    assert.equal(result.tokenIdBuffer.destroyed, false);
    assert.equal(getBufferPool().getStats().activeBuffers, 2);

    done.resolve();
    await flushMicrotasks();
    assert.equal(
      device.uniformBuffers[0].destroyed,
      true,
      'uniformBuffer must be destroyed after onSubmittedWorkDone resolves'
    );
    assert.equal(result.outputBuffer.destroyed, false);
    assert.equal(result.tokenIdBuffer.destroyed, false);

    releaseBuffer(result.outputBuffer);
    releaseBuffer(result.tokenIdBuffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 2. Success path with rejecting onSubmittedWorkDone: uniform buffer is still destroyed
  //    without triggering an unhandled rejection.
  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
    resetRuntime(device);
    const { inputTensor, lmHead } = makeInputs();
    const result = await callKernel(device, inputTensor, lmHead);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, false);

    done.reject(new Error('device lost during submit'));
    await flushMicrotasks();
    assert.equal(
      device.uniformBuffers[0].destroyed,
      true,
      'uniformBuffer must still be destroyed when onSubmittedWorkDone rejects'
    );
    assert.equal(unhandledRejections.length, 0, 'rejecting onSubmittedWorkDone must not cause unhandledRejection');

    releaseBuffer(result.outputBuffer);
    releaseBuffer(result.tokenIdBuffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 3. Pre-dispatch failures (never-resolving onSubmittedWorkDone proves immediate destroy):
  //    createComputePipelineAsync throw, createBindGroup throw, and writeBuffer throws.
  {
    const neverDone = () => new Promise(() => {});

    for (const [label, opts, errPattern, expectUniformCount] of [
      ['pipeline_throw', { throwOnPipeline: true }, /createComputePipelineAsync failed/, 1],
      ['bindgroup_throw', { throwOnCreateBindGroup: true }, /createBindGroup failed/, 1],
      ['upload_token_ids_throw', { throwOnWriteBufferAt: 1 }, /writeBuffer failed at 1/, 0],
      ['upload_uniform_throw', { throwOnWriteBufferAt: 2 }, /writeBuffer failed at 2/, 1],
    ]) {
      const device = createFakeDevice({ onSubmittedWorkDone: neverDone, ...opts });
      resetRuntime(device);
      const { inputTensor, lmHead } = makeInputs();
      await assert.rejects(() => callKernel(device, inputTensor, lmHead), errPattern);
      assert.equal(
        getBufferPool().getStats().activeBuffers,
        0,
        `${label}: tokenIdBuffer and outputBuffer must be released on failure`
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

  // 4. Dispatch failures (createCommandEncoder throw and queue.submit throw):
  //    tokenIdBuffer and outputBuffer released immediately, uniformBuffer destroyed after queue settles.
  for (const [label, opts, errPattern] of [
    ['command_encoder_throw', { throwOnCreateCommandEncoder: true }, /createCommandEncoder failed/],
    ['queue_submit_throw', { throwOnQueueSubmit: true }, /queue\.submit failed/],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const { inputTensor, lmHead } = makeInputs();
    await assert.rejects(() => callKernel(device, inputTensor, lmHead), errPattern);
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: acquired buffers leaked`);
    await flushMicrotasks();
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, true, `${label}: uniformBuffer leaked`);
    resetRuntime();
  }

  // 5. Second acquireBuffer (outputBuffer) failure must release tokenIdBuffer and allocate zero uniforms.
  {
    const device = createFakeDevice({ throwOnStorageBufferAt: 2 });
    resetRuntime(device);
    const { inputTensor, lmHead } = makeInputs();
    await assert.rejects(
      () => callKernel(device, inputTensor, lmHead),
      /storage createBuffer failed at 2/
    );
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      'second acquireBuffer throw must release already-acquired tokenIdBuffer'
    );
    assert.equal(device.uniformBuffers.length, 0, 'no uniform buffer should be created after acquireBuffer failure');
    resetRuntime();
  }

  assert.equal(unhandledRejections.length, 0, 'expected zero unhandled rejections across all cases');
} finally {
  process.off('unhandledRejection', onUnhandledRejection);
  resetRuntime();
  if (ORIGINAL_GPU_BUFFER === undefined) {
    delete globalThis.GPUBuffer;
  } else {
    globalThis.GPUBuffer = ORIGINAL_GPU_BUFFER;
  }
}

console.log('lm-head-select-logits-cleanup.test: ok');
