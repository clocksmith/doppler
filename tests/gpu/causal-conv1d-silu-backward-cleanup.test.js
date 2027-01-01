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
  runCausalConv1dSiluBackward,
  recordCausalConv1dSiluBackward,
} = await import('../../src/gpu/kernels/backward/causal_conv1d_silu_backward.js');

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
  throwOnPipelineAt = null,
  throwOnBindGroupAt = null,
  throwOnCommandEncoderAt = null,
  throwOnBeginComputePassAt = null,
  throwOnDispatchWorkgroupsAt = null,
  throwOnQueueSubmitAt = null,
} = {}) {
  const uniformBuffers = [];
  let storageBufferCount = 0;
  let uniformBufferCount = 0;
  let pipelineCount = 0;
  let bindGroupCount = 0;
  let encoderCount = 0;
  let computePassCount = 0;
  let dispatchCount = 0;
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
          computePassCount += 1;
          if (computePassCount === throwOnBeginComputePassAt) {
            throw new Error(`beginComputePass failed at ${computePassCount}`);
          }
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {
              dispatchCount += 1;
              if (dispatchCount === throwOnDispatchWorkgroupsAt) {
                throw new Error(`dispatchWorkgroups failed at ${dispatchCount}`);
              }
            },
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

function makeInputs(numTokens = 4, channels = 8, kernelSize = 3) {
  const input = createTensor(
    new FakeBuffer({ label: 'input', size: numTokens * channels * 4, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [numTokens, channels],
    'input'
  );
  const weight = createTensor(
    new FakeBuffer({ label: 'weight', size: channels * kernelSize * 4, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [channels, kernelSize],
    'weight'
  );
  const gradOutput = createTensor(
    new FakeBuffer({ label: 'grad_output', size: numTokens * channels * 4, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [numTokens, channels],
    'grad_output'
  );
  return { input, weight, gradOutput };
}

function baseOptions(overrides = {}) {
  return {
    numTokens: 4,
    channels: 8,
    kernelSize: 3,
    ...overrides,
  };
}

const unhandledRejections = [];
const onUnhandledRejection = (reason) => {
  unhandledRejections.push(reason);
};
process.on('unhandledRejection', onUnhandledRejection);

try {
  // 1. Immediate success: uniform stays alive until onSubmittedWorkDone resolves.
  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
    resetRuntime(device);
    const { input, weight, gradOutput } = makeInputs();
    const result = await runCausalConv1dSiluBackward(input, weight, gradOutput, baseOptions());

    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      false,
      'uniformBuffer must stay alive while onSubmittedWorkDone is pending'
    );
    assert.equal(result.buffer.destroyed, false);
    assert.equal(getBufferPool().getStats().activeBuffers, 1);

    done.resolve();
    await flushMicrotasks();
    assert.equal(
      device.uniformBuffers[0].destroyed,
      true,
      'uniformBuffer must be destroyed after onSubmittedWorkDone resolves'
    );
    assert.equal(result.buffer.destroyed, false);

    releaseBuffer(result.buffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 2. Rejecting onSubmittedWorkDone destroys uniform without unhandledRejection.
  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
    resetRuntime(device);
    const { input, weight, gradOutput } = makeInputs();
    const result = await runCausalConv1dSiluBackward(input, weight, gradOutput, baseOptions());

    done.reject(new Error('device lost during submit'));
    await flushMicrotasks();
    assert.equal(device.uniformBuffers[0].destroyed, true);
    assert.equal(unhandledRejections.length, 0);

    releaseBuffer(result.buffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 3. Immediate pre-dispatch failures release owned outputBuf and destroy uniform immediately.
  {
    const neverDone = () => new Promise(() => {});
    for (const [label, opts, pattern, expectUniform] of [
      ['acquire_throw', { throwOnStorageBufferAt: 1 }, /storage createBuffer failed at 1/, false],
      ['pipeline_throw', { throwOnPipelineAt: 1 }, /createComputePipelineAsync failed at 1/, false],
      ['uniform_throw', { throwOnUniformBufferAt: 1 }, /uniform createBuffer failed at 1/, false],
      ['bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, true],
    ]) {
      const device = createFakeDevice({ onSubmittedWorkDone: neverDone, ...opts });
      resetRuntime(device);
      const { input, weight, gradOutput } = makeInputs();
      await assert.rejects(() => runCausalConv1dSiluBackward(input, weight, gradOutput, baseOptions()), pattern);
      assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: owned outputBuf must be released`);
      assert.equal(device.uniformBuffers.length, expectUniform ? 1 : 0);
      if (expectUniform) {
        assert.equal(
          device.uniformBuffers[0].destroyed,
          true,
          `${label}: pre-dispatch uniformBuffer must be destroyed immediately`
        );
      }
      resetRuntime();
    }
  }

  // 4. Immediate dispatch failures release owned outputBuf and defer uniform destroy.
  for (const [label, opts, pattern] of [
    ['dispatch_encoder_throw', { throwOnCommandEncoderAt: 1 }, /createCommandEncoder failed at 1/],
    ['dispatch_submit_throw', { throwOnQueueSubmitAt: 1 }, /queue\.submit failed at 1/],
  ]) {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise, ...opts });
    resetRuntime(device);
    const { input, weight, gradOutput } = makeInputs();
    await assert.rejects(() => runCausalConv1dSiluBackward(input, weight, gradOutput, baseOptions()), pattern);
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: owned outputBuf must be released`);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      false,
      `${label}: uniformBuffer must stay alive while onSubmittedWorkDone is pending`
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

  // 5. Immediate preserves caller-provided outputBuffer on failure.
  for (const [label, opts, pattern] of [
    ['caller_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/],
    ['caller_submit_throw', { throwOnQueueSubmitAt: 1 }, /queue\.submit failed at 1/],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const { input, weight, gradOutput } = makeInputs();
    const callerOut = new FakeBuffer({ label: 'caller_out', size: 4 * 8 * 4, usage: GPUBufferUsage.STORAGE });
    await assert.rejects(
      () => runCausalConv1dSiluBackward(input, weight, gradOutput, baseOptions({ outputBuffer: callerOut })),
      pattern
    );
    await flushMicrotasks();
    assert.equal(callerOut.destroyed, false, `${label}: caller outputBuffer must not be released`);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    assert.equal(device.uniformBuffers[0].destroyed, true);
    resetRuntime();
  }

  // 6. Recorded success: recorder-owned uniform untouched, caller owns returned output.
  {
    const device = createFakeDevice();
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'conv1d_bwd_ok');
    const { input, weight, gradOutput } = makeInputs();
    const result = await recordCausalConv1dSiluBackward(recorder, input, weight, gradOutput, baseOptions());
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, false, 'recorder-owned uniform must stay alive');
    assert.equal(getBufferPool().getStats().activeBuffers, 1);
    assert.equal(recorder.getStats().pooledBufferCount, 0);

    releaseBuffer(result.buffer);
    recorder.abort();
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 7. Recorded pre-dispatch failures release owned outputBuf immediately (not tracked)
  //    and leave recorder-owned uniform untouched.
  for (const [label, opts, pattern, expectUniform] of [
    ['record_pipeline_throw', { throwOnPipelineAt: 1 }, /createComputePipelineAsync failed at 1/, false],
    ['record_uniform_throw', { throwOnUniformBufferAt: 1 }, /uniform createBuffer failed at 1/, false],
    ['record_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, true],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const recorder = new CommandRecorder(device, label);
    const { input, weight, gradOutput } = makeInputs();
    await assert.rejects(
      () => recordCausalConv1dSiluBackward(recorder, input, weight, gradOutput, baseOptions()),
      pattern
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: unreferenced outputBuf released`);
    assert.equal(recorder.getStats().pooledBufferCount, 0, `${label}: nothing tracked pre-dispatch`);
    assert.equal(device.uniformBuffers.length, expectUniform ? 1 : 0);
    if (expectUniform) {
      assert.equal(device.uniformBuffers[0].destroyed, false, `${label}: recorder-owned uniform untouched`);
    }
    recorder.abort();
    resetRuntime();
  }

  // 8. Recorded failures at recordDispatch track owned outputBuf via recorder.trackTemporaryBuffer
  //    until recorder.abort() or submitted work completes.
  for (const [label, opts, pattern] of [
    ['record_dispatch_begin_pass_throw', { throwOnBeginComputePassAt: 1 }, /beginComputePass failed at 1/],
    ['record_dispatch_workgroups_throw', { throwOnDispatchWorkgroupsAt: 1 }, /dispatchWorkgroups failed at 1/],
  ]) {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise, ...opts });
    resetRuntime(device);
    const recorder = new CommandRecorder(device, label);
    const { input, weight, gradOutput } = makeInputs();
    await assert.rejects(
      () => recordCausalConv1dSiluBackward(recorder, input, weight, gradOutput, baseOptions()),
      pattern
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 1, `${label}: owned outputBuf stays active`);
    assert.equal(recorder.getStats().pooledBufferCount, 1, `${label}: owned outputBuf tracked by recorder`);
    assert.equal(device.uniformBuffers[0].destroyed, false, `${label}: recorder-owned uniform untouched`);

    recorder.submit();
    assert.equal(getBufferPool().getStats().activeBuffers, 1, `${label}: stays active while submit pending`);
    done.resolve();
    await flushMicrotasks();
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: released after submit completes`);
    assert.equal(device.uniformBuffers[0].destroyed, false);
    resetRuntime();
  }

  // 9. Recorded preserves caller-provided outputBuffer on failure (neither released nor tracked).
  for (const [label, opts, pattern] of [
    ['record_caller_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/],
    ['record_caller_dispatch_throw', { throwOnDispatchWorkgroupsAt: 1 }, /dispatchWorkgroups failed at 1/],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const recorder = new CommandRecorder(device, label);
    const { input, weight, gradOutput } = makeInputs();
    const callerOut = new FakeBuffer({ label: 'caller_out', size: 4 * 8 * 4, usage: GPUBufferUsage.STORAGE });
    await assert.rejects(
      () => recordCausalConv1dSiluBackward(recorder, input, weight, gradOutput, baseOptions({ outputBuffer: callerOut })),
      pattern
    );
    assert.equal(recorder.getStats().pooledBufferCount, 0, `${label}: caller outputBuffer must not be tracked`);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    recorder.abort();
    assert.equal(callerOut.destroyed, false, `${label}: caller outputBuffer must not be destroyed`);
    assert.equal(device.uniformBuffers[0].destroyed, false, `${label}: recorder-owned uniform untouched`);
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

console.log('causal-conv1d-silu-backward-cleanup.test: ok');
