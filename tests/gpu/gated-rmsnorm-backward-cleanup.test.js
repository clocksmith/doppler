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
  runGatedRmsNormBackward,
  recordGatedRmsNormBackward,
} = await import('../../src/gpu/kernels/backward/gated_rmsnorm_backward.js');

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

function makeInputs(rows = 4, width = 16) {
  const bytes = rows * width * 4;
  const input = createTensor(
    new FakeBuffer({ label: 'input', size: bytes, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [rows, width],
    'input'
  );
  const gate = createTensor(
    new FakeBuffer({ label: 'gate', size: bytes, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [rows, width],
    'gate'
  );
  const weight = createTensor(
    new FakeBuffer({ label: 'weight', size: width * 4, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [width],
    'weight'
  );
  const gradOutput = createTensor(
    new FakeBuffer({ label: 'grad_output', size: bytes, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [rows, width],
    'grad_output'
  );
  return { input, gate, weight, gradOutput };
}

function baseOptions(overrides = {}) {
  return {
    rows: 4,
    width: 16,
    eps: 1e-5,
    ...overrides,
  };
}

const unhandledRejections = [];
const onUnhandledRejection = (reason) => {
  unhandledRejections.push(reason);
};
process.on('unhandledRejection', onUnhandledRejection);

try {
  // 1. Immediate success: uniform stays alive until onSubmittedWorkDone resolves,
  //    caller owns returned gradInput and gradGate buffers.
  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
    resetRuntime(device);
    const { input, gate, weight, gradOutput } = makeInputs();
    const result = await runGatedRmsNormBackward(input, gate, weight, gradOutput, baseOptions());

    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      false,
      'uniformBuffer must stay alive while onSubmittedWorkDone is pending'
    );
    assert.equal(result.gradInput.buffer.destroyed, false);
    assert.equal(result.gradGate.buffer.destroyed, false);
    assert.equal(getBufferPool().getStats().activeBuffers, 2);

    done.resolve();
    await flushMicrotasks();
    assert.equal(
      device.uniformBuffers[0].destroyed,
      true,
      'uniformBuffer must be destroyed after onSubmittedWorkDone resolves'
    );

    releaseBuffer(result.gradInput.buffer);
    releaseBuffer(result.gradGate.buffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 2. Rejecting onSubmittedWorkDone destroys uniform without unhandledRejection.
  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
    resetRuntime(device);
    const { input, gate, weight, gradOutput } = makeInputs();
    const result = await runGatedRmsNormBackward(input, gate, weight, gradOutput, baseOptions());

    done.reject(new Error('device lost during submit'));
    await flushMicrotasks();
    assert.equal(device.uniformBuffers[0].destroyed, true);
    assert.equal(unhandledRejections.length, 0);

    releaseBuffer(result.gradInput.buffer);
    releaseBuffer(result.gradGate.buffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 3. Immediate pre-dispatch failures (including partial acquisition failure) release all
  //    acquired owned buffers and destroy any uniform immediately.
  {
    const neverDone = () => new Promise(() => {});
    for (const [label, opts, pattern, expectUniform] of [
      ['acquire_grad_input_throw', { throwOnStorageBufferAt: 1 }, /storage createBuffer failed at 1/, false],
      ['acquire_grad_gate_throw', { throwOnStorageBufferAt: 2 }, /storage createBuffer failed at 2/, false],
      ['pipeline_throw', { throwOnPipelineAt: 1 }, /createComputePipelineAsync failed at 1/, false],
      ['uniform_throw', { throwOnUniformBufferAt: 1 }, /uniform createBuffer failed at 1/, false],
      ['bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, true],
    ]) {
      const device = createFakeDevice({ onSubmittedWorkDone: neverDone, ...opts });
      resetRuntime(device);
      const { input, gate, weight, gradOutput } = makeInputs();
      await assert.rejects(
        () => runGatedRmsNormBackward(input, gate, weight, gradOutput, baseOptions()),
        pattern
      );
      assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: owned buffers must be released`);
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

  // 4. Immediate dispatch failures release owned buffers immediately and defer uniform destroy.
  for (const [label, opts, pattern] of [
    ['dispatch_encoder_throw', { throwOnCommandEncoderAt: 1 }, /createCommandEncoder failed at 1/],
    ['dispatch_submit_throw', { throwOnQueueSubmitAt: 1 }, /queue\.submit failed at 1/],
  ]) {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise, ...opts });
    resetRuntime(device);
    const { input, gate, weight, gradOutput } = makeInputs();
    await assert.rejects(
      () => runGatedRmsNormBackward(input, gate, weight, gradOutput, baseOptions()),
      pattern
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: owned buffers must be released`);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      false,
      `${label}: uniformBuffer must stay alive while onSubmittedWorkDone is pending`
    );
    done.resolve();
    await flushMicrotasks();
    assert.equal(device.uniformBuffers[0].destroyed, true, `${label}: uniformBuffer destroyed after submit`);
    resetRuntime();
  }

  // 5. Immediate preserves caller-provided gradInputBuffer and gradGateBuffer on failure.
  for (const [label, opts, pattern, provideInput, provideGate] of [
    ['caller_both_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, true, true],
    ['caller_both_submit_throw', { throwOnQueueSubmitAt: 1 }, /queue\.submit failed at 1/, true, true],
    ['caller_input_only_acquire_gate_throw', { throwOnStorageBufferAt: 1 }, /storage createBuffer failed at 1/, true, false],
    ['caller_input_only_submit_throw', { throwOnQueueSubmitAt: 1 }, /queue\.submit failed at 1/, true, false],
    ['caller_gate_only_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, false, true],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const { input, gate, weight, gradOutput } = makeInputs();
    const callerIn = provideInput
      ? new FakeBuffer({ label: 'caller_in', size: 4 * 16 * 4, usage: GPUBufferUsage.STORAGE })
      : null;
    const callerGate = provideGate
      ? new FakeBuffer({ label: 'caller_gate', size: 4 * 16 * 4, usage: GPUBufferUsage.STORAGE })
      : null;
    await assert.rejects(
      () => runGatedRmsNormBackward(
        input,
        gate,
        weight,
        gradOutput,
        baseOptions({ gradInputBuffer: callerIn, gradGateBuffer: callerGate })
      ),
      pattern
    );
    await flushMicrotasks();
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: owned buffers released`);
    if (callerIn) assert.equal(callerIn.destroyed, false, `${label}: caller gradInputBuffer untouched`);
    if (callerGate) assert.equal(callerGate.destroyed, false, `${label}: caller gradGateBuffer untouched`);
    for (const uniform of device.uniformBuffers) {
      assert.equal(uniform.destroyed, true, `${label}: uniform destroyed`);
    }
    resetRuntime();
  }

  // 6. Recorded success: recorder-owned uniform untouched, caller owns both outputs.
  {
    const device = createFakeDevice();
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'gated_rms_bwd_ok');
    const { input, gate, weight, gradOutput } = makeInputs();
    const result = await recordGatedRmsNormBackward(recorder, input, gate, weight, gradOutput, baseOptions());
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, false, 'recorder-owned uniform untouched');
    assert.equal(getBufferPool().getStats().activeBuffers, 2);
    assert.equal(recorder.getStats().pooledBufferCount, 0);

    releaseBuffer(result.gradInput.buffer);
    releaseBuffer(result.gradGate.buffer);
    recorder.abort();
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 7. Recorded pre-dispatch failures release owned buffers immediately (not tracked).
  for (const [label, opts, pattern, expectUniform] of [
    ['record_acquire_gate_throw', { throwOnStorageBufferAt: 2 }, /storage createBuffer failed at 2/, false],
    ['record_pipeline_throw', { throwOnPipelineAt: 1 }, /createComputePipelineAsync failed at 1/, false],
    ['record_uniform_throw', { throwOnUniformBufferAt: 1 }, /uniform createBuffer failed at 1/, false],
    ['record_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, true],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const recorder = new CommandRecorder(device, label);
    const { input, gate, weight, gradOutput } = makeInputs();
    await assert.rejects(
      () => recordGatedRmsNormBackward(recorder, input, gate, weight, gradOutput, baseOptions()),
      pattern
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: owned buffers released immediately`);
    assert.equal(recorder.getStats().pooledBufferCount, 0, `${label}: nothing tracked pre-dispatch`);
    assert.equal(device.uniformBuffers.length, expectUniform ? 1 : 0);
    if (expectUniform) {
      assert.equal(device.uniformBuffers[0].destroyed, false, `${label}: recorder-owned uniform untouched`);
    }
    recorder.abort();
    resetRuntime();
  }

  // 8. Recorded dispatch failures track both owned buffers until abort or submit completion.
  for (const [label, opts, pattern] of [
    ['record_dispatch_begin_pass_throw', { throwOnBeginComputePassAt: 1 }, /beginComputePass failed at 1/],
    ['record_dispatch_workgroups_throw', { throwOnDispatchWorkgroupsAt: 1 }, /dispatchWorkgroups failed at 1/],
  ]) {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise, ...opts });
    resetRuntime(device);
    const recorder = new CommandRecorder(device, label);
    const { input, gate, weight, gradOutput } = makeInputs();
    await assert.rejects(
      () => recordGatedRmsNormBackward(recorder, input, gate, weight, gradOutput, baseOptions()),
      pattern
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 2, `${label}: both owned buffers stay active`);
    assert.equal(recorder.getStats().pooledBufferCount, 2, `${label}: both owned buffers tracked`);
    assert.equal(device.uniformBuffers[0].destroyed, false, `${label}: recorder-owned uniform untouched`);

    recorder.submit();
    assert.equal(getBufferPool().getStats().activeBuffers, 2, `${label}: stays active while submit pending`);
    done.resolve();
    await flushMicrotasks();
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: released after submit completes`);
    assert.equal(device.uniformBuffers[0].destroyed, false);
    resetRuntime();
  }

  // 9. Recorded preserves caller-provided buffers on failure (neither released nor tracked).
  for (const [label, opts, pattern, provideInput, provideGate, expectedTracked] of [
    ['record_caller_both_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, true, true, 0],
    ['record_caller_both_dispatch_throw', { throwOnDispatchWorkgroupsAt: 1 }, /dispatchWorkgroups failed at 1/, true, true, 0],
    ['record_caller_input_only_dispatch_throw', { throwOnDispatchWorkgroupsAt: 1 }, /dispatchWorkgroups failed at 1/, true, false, 1],
    ['record_caller_gate_only_dispatch_throw', { throwOnDispatchWorkgroupsAt: 1 }, /dispatchWorkgroups failed at 1/, false, true, 1],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const recorder = new CommandRecorder(device, label);
    const { input, gate, weight, gradOutput } = makeInputs();
    const callerIn = provideInput
      ? new FakeBuffer({ label: 'caller_in', size: 4 * 16 * 4, usage: GPUBufferUsage.STORAGE })
      : null;
    const callerGate = provideGate
      ? new FakeBuffer({ label: 'caller_gate', size: 4 * 16 * 4, usage: GPUBufferUsage.STORAGE })
      : null;
    await assert.rejects(
      () => recordGatedRmsNormBackward(
        recorder,
        input,
        gate,
        weight,
        gradOutput,
        baseOptions({ gradInputBuffer: callerIn, gradGateBuffer: callerGate })
      ),
      pattern
    );
    assert.equal(recorder.getStats().pooledBufferCount, expectedTracked, `${label}: tracked count`);
    assert.equal(getBufferPool().getStats().activeBuffers, expectedTracked, `${label}: active count`);
    recorder.abort();
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    if (callerIn) assert.equal(callerIn.destroyed, false, `${label}: caller gradInputBuffer untouched`);
    if (callerGate) assert.equal(callerGate.destroyed, false, `${label}: caller gradGateBuffer untouched`);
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

console.log('gated-rmsnorm-backward-cleanup.test: ok');
