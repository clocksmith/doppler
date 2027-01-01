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
const {
  destroyBufferPool,
  getBufferPool,
  releaseBuffer,
} = await import('../../src/memory/buffer-pool.js');
const { clearPipelineCaches } = await import('../../src/gpu/kernels/pipeline-cache.js');
const { clearShaderCaches } = await import('../../src/gpu/kernels/shader-cache.js');
const {
  runConv2DBackward,
  recordConv2DBackward,
} = await import('../../src/gpu/kernels/backward/conv2d_backward.js');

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
  throwOnPipelineAt = null,
  throwOnBindGroupAt = null,
  throwOnCommandEncoderAt = null,
  throwOnQueueSubmitAt = null,
} = {}) {
  const uniformBuffers = [];
  let storageBufferCount = 0;
  let pipelineCount = 0;
  let bindGroupCount = 0;
  let encoderCount = 0;
  let submitCount = 0;

  return {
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
      writeBuffer() {},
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
}

function resetRuntime(device = null) {
  destroyBufferPool();
  clearPipelineCaches();
  clearShaderCaches();
  setDevice(device, { platformConfig: null });
  if (device) {
    getBufferPool().configure({ enablePooling: false });
  }
}

function makeInputs() {
  const input = createTensor(
    new FakeBuffer({ label: 'input', size: 2 * 4 * 4 * 4, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [2, 4, 4],
    'input'
  );
  const weight = createTensor(
    new FakeBuffer({ label: 'weight', size: 3 * 2 * 3 * 3 * 4, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [3, 2, 3, 3],
    'weight'
  );
  const gradOutput = createTensor(
    new FakeBuffer({ label: 'grad_output', size: 3 * 4 * 4 * 4, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [3, 4, 4],
    'grad_output'
  );
  return { input, weight, gradOutput };
}

function baseOptions(overrides = {}) {
  return {
    inChannels: 2,
    outChannels: 3,
    height: 4,
    width: 4,
    outHeight: 4,
    outWidth: 4,
    kernelH: 3,
    kernelW: 3,
    stride: 1,
    pad: 1,
    ...overrides,
  };
}

const unhandledRejections = [];
const onUnhandledRejection = (reason) => {
  unhandledRejections.push(reason);
};
process.on('unhandledRejection', onUnhandledRejection);

try {
  // 1. runConv2DBackward success: uniform stays alive until onSubmittedWorkDone resolves,
  //    caller owns returned gradInput and gradWeight buffers.
  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
    resetRuntime(device);
    const { input, weight, gradOutput } = makeInputs();
    const result = await runConv2DBackward(input, weight, gradOutput, baseOptions());

    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      false,
      'uniformBuffer must stay alive while onSubmittedWorkDone is pending'
    );
    assert.equal(result.gradInput.buffer.destroyed, false);
    assert.equal(result.gradWeight.buffer.destroyed, false);
    assert.equal(getBufferPool().getStats().activeBuffers, 2);

    done.resolve();
    await flushMicrotasks();
    assert.equal(
      device.uniformBuffers[0].destroyed,
      true,
      'uniformBuffer must be destroyed after onSubmittedWorkDone resolves'
    );
    assert.equal(result.gradInput.buffer.destroyed, false);
    assert.equal(result.gradWeight.buffer.destroyed, false);

    releaseBuffer(result.gradInput.buffer);
    releaseBuffer(result.gradWeight.buffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 2. runConv2DBackward rejecting onSubmittedWorkDone destroys uniform without unhandledRejection.
  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
    resetRuntime(device);
    const { input, weight, gradOutput } = makeInputs();
    const result = await runConv2DBackward(input, weight, gradOutput, baseOptions());

    done.reject(new Error('device lost during submit'));
    await flushMicrotasks();
    assert.equal(device.uniformBuffers[0].destroyed, true);
    assert.equal(unhandledRejections.length, 0);

    releaseBuffer(result.gradInput.buffer);
    releaseBuffer(result.gradWeight.buffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 3. runConv2DBackward pre-dispatch failures on first branch with never-resolving onSubmittedWorkDone:
  //    uniform destroyed immediately and any acquired buffer released.
  {
    const neverDone = () => new Promise(() => {});
    for (const [label, opts, pattern] of [
      ['grad_input_acquire_throw', { throwOnStorageBufferAt: 1 }, /storage createBuffer failed at 1/],
      ['grad_input_pipeline_throw', { throwOnPipelineAt: 1 }, /createComputePipelineAsync failed at 1/],
      ['grad_input_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/],
    ]) {
      const device = createFakeDevice({ onSubmittedWorkDone: neverDone, ...opts });
      resetRuntime(device);
      const { input, weight, gradOutput } = makeInputs();
      await assert.rejects(() => runConv2DBackward(input, weight, gradOutput, baseOptions()), pattern);
      assert.equal(
        getBufferPool().getStats().activeBuffers,
        0,
        `${label}: acquired buffers must be released on failure`
      );
      assert.equal(device.uniformBuffers.length, 1);
      assert.equal(
        device.uniformBuffers[0].destroyed,
        true,
        `${label}: pre-dispatch uniformBuffer must be destroyed immediately`
      );
      resetRuntime();
    }
  }

  // 4. runConv2DBackward failure during second branch AFTER first branch dispatched:
  //    both gradInputBuffer and any gradWeightBuffer released immediately, while uniform stays alive
  //    until onSubmittedWorkDone resolves (protecting the first submitted dispatch).
  for (const [label, opts, pattern] of [
    ['grad_weight_acquire_throw', { throwOnStorageBufferAt: 2 }, /storage createBuffer failed at 2/],
    ['grad_weight_pipeline_throw', { throwOnPipelineAt: 2 }, /createComputePipelineAsync failed at 2/],
    ['grad_weight_bindgroup_throw', { throwOnBindGroupAt: 2 }, /createBindGroup failed at 2/],
    ['grad_weight_encoder_throw', { throwOnCommandEncoderAt: 2 }, /createCommandEncoder failed at 2/],
    ['grad_weight_submit_throw', { throwOnQueueSubmitAt: 2 }, /queue\.submit failed at 2/],
  ]) {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise, ...opts });
    resetRuntime(device);
    const { input, weight, gradOutput } = makeInputs();
    await assert.rejects(() => runConv2DBackward(input, weight, gradOutput, baseOptions()), pattern);
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      `${label}: gradInputBuffer and gradWeightBuffer must be released on failure`
    );
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      false,
      `${label}: uniformBuffer must stay alive for first dispatch until onSubmittedWorkDone resolves`
    );
    done.resolve();
    await flushMicrotasks();
    assert.equal(
      device.uniformBuffers[0].destroyed,
      true,
      `${label}: uniformBuffer must be destroyed after onSubmittedWorkDone resolves`
    );
    resetRuntime();
  }

  // 5. runConv2DBackward dispatch failure on first branch releases gradInputBuffer and destroys uniform.
  for (const [label, opts, pattern] of [
    ['grad_input_encoder_throw', { throwOnCommandEncoderAt: 1 }, /createCommandEncoder failed at 1/],
    ['grad_input_submit_throw', { throwOnQueueSubmitAt: 1 }, /queue\.submit failed at 1/],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const { input, weight, gradOutput } = makeInputs();
    await assert.rejects(() => runConv2DBackward(input, weight, gradOutput, baseOptions()), pattern);
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: gradInputBuffer must be released`);
    await flushMicrotasks();
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, true, `${label}: uniformBuffer must be destroyed`);
    resetRuntime();
  }

  // 6. runConv2DBackward with both branches disabled destroys uniform immediately.
  {
    const neverDone = () => new Promise(() => {});
    const device = createFakeDevice({ onSubmittedWorkDone: neverDone });
    resetRuntime(device);
    const { input, weight, gradOutput } = makeInputs();
    const result = await runConv2DBackward(
      input,
      weight,
      gradOutput,
      baseOptions({ computeGradInput: false, computeGradWeight: false })
    );
    assert.equal(result.gradInput, null);
    assert.equal(result.gradWeight, null);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      true,
      'no-dispatch uniformBuffer must be destroyed immediately'
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 7. recordConv2DBackward: kernel-acquired buffers on failure are handed to recorder.trackTemporaryBuffer
  //    so buffers referenced by an already-recorded dispatch stay active until recorder.abort() or submit().
  {
    const device = createFakeDevice();
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'conv2d_bwd_ok');
    const { input, weight, gradOutput } = makeInputs();
    const result = await recordConv2DBackward(recorder, input, weight, gradOutput, baseOptions());
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, false, 'recorder-owned uniform must stay alive');
    assert.equal(getBufferPool().getStats().activeBuffers, 2);
    releaseBuffer(result.gradInput.buffer);
    releaseBuffer(result.gradWeight.buffer);
    recorder.abort();
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  for (const [label, opts, pattern, expectedTracked] of [
    ['record_grad_input_pipeline_throw', { throwOnPipelineAt: 1 }, /createComputePipelineAsync failed at 1/, 1],
    ['record_grad_input_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, 1],
    ['record_grad_weight_acquire_throw', { throwOnStorageBufferAt: 2 }, /storage createBuffer failed at 2/, 1],
    ['record_grad_weight_pipeline_throw', { throwOnPipelineAt: 2 }, /createComputePipelineAsync failed at 2/, 2],
    ['record_grad_weight_bindgroup_throw', { throwOnBindGroupAt: 2 }, /createBindGroup failed at 2/, 2],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const recorder = new CommandRecorder(device, label);
    const { input, weight, gradOutput } = makeInputs();
    await assert.rejects(() => recordConv2DBackward(recorder, input, weight, gradOutput, baseOptions()), pattern);
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      expectedTracked,
      `${label}: acquired buffers must remain active until recorder aborts or submits`
    );
    assert.equal(
      recorder.getStats().pooledBufferCount,
      expectedTracked,
      `${label}: acquired buffers must be tracked by recorder`
    );
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      false,
      `${label}: recorder-owned uniformBuffer must not be destroyed by kernel`
    );
    recorder.abort();
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      `${label}: tracked buffers must be released when recorder aborts`
    );
    resetRuntime();
  }

  // 8. recordConv2DBackward failure caught and recorder submitted anyway:
  //    already-recorded gradInput dispatch retains its buffer until submitted GPU work completes.
  {
    const done = createDeferred();
    const device = createFakeDevice({
      onSubmittedWorkDone: () => done.promise,
      throwOnBindGroupAt: 2,
    });
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'conv2d_bwd_partial_submit');
    const { input, weight, gradOutput } = makeInputs();
    await assert.rejects(
      () => recordConv2DBackward(recorder, input, weight, gradOutput, baseOptions()),
      /createBindGroup failed at 2/
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 2);
    assert.equal(recorder.getStats().pooledBufferCount, 2);

    recorder.submit();
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      2,
      'tracked buffers must stay active while submitted recorder work is still pending'
    );
    done.resolve();
    await flushMicrotasks();
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      'tracked buffers must be released once submitted recorder work completes'
    );
    assert.equal(device.uniformBuffers[0].destroyed, false);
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

console.log('conv2d-backward-cleanup.test: ok');
