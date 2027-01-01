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
  runLayerNormBackward,
  recordLayerNormBackward,
} = await import('../../src/gpu/kernels/backward/layernorm_backward.js');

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
  throwOnPipelineAt = null,
  throwOnBindGroupAt = null,
  throwOnCommandEncoderAt = null,
  throwOnClearBufferAt = null,
  throwOnBeginComputePassAt = null,
  throwOnDispatchWorkgroupsAt = null,
  throwOnQueueSubmitAt = null,
} = {}) {
  const uniformBuffers = [];
  let storageBufferCount = 0;
  let uniformBufferCount = 0;
  let writeBufferCount = 0;
  let pipelineCount = 0;
  let bindGroupCount = 0;
  let encoderCount = 0;
  let clearBufferCount = 0;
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
      writeBuffer() {
        writeBufferCount += 1;
        if (writeBufferCount === throwOnWriteBufferAt) {
          throw new Error(`queue.writeBuffer failed at ${writeBufferCount}`);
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
        clearBuffer() {
          clearBufferCount += 1;
          if (clearBufferCount === throwOnClearBufferAt) {
            throw new Error(`encoder.clearBuffer failed at ${clearBufferCount}`);
          }
        },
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

function makeInputs(numTokens = 4, hiddenSize = 16) {
  const input = createTensor(
    new FakeBuffer({ label: 'input', size: numTokens * hiddenSize * 4, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [numTokens, hiddenSize],
    'input'
  );
  const weight = createTensor(
    new FakeBuffer({ label: 'weight', size: hiddenSize * 4, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [hiddenSize],
    'weight'
  );
  const gradOutput = createTensor(
    new FakeBuffer({ label: 'grad_output', size: numTokens * hiddenSize * 4, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [numTokens, hiddenSize],
    'grad_output'
  );
  return { input, weight, gradOutput };
}

function baseOptions(overrides = {}) {
  return {
    numTokens: 4,
    hiddenSize: 16,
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
  // 1. runLayerNormBackward success: uniform stays alive until onSubmittedWorkDone resolves,
  //    caller owns returned gradInput, gradWeight, and gradBias buffers.
  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
    resetRuntime(device);
    const { input, weight, gradOutput } = makeInputs();
    const result = await runLayerNormBackward(input, weight, gradOutput, baseOptions());

    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      false,
      'uniformBuffer must stay alive while onSubmittedWorkDone is pending'
    );
    assert.equal(result.gradInput.buffer.destroyed, false);
    assert.equal(result.gradWeight.buffer.destroyed, false);
    assert.equal(result.gradBias.buffer.destroyed, false);
    assert.equal(getBufferPool().getStats().activeBuffers, 3);

    done.resolve();
    await flushMicrotasks();
    assert.equal(
      device.uniformBuffers[0].destroyed,
      true,
      'uniformBuffer must be destroyed after onSubmittedWorkDone resolves'
    );
    assert.equal(result.gradInput.buffer.destroyed, false);
    assert.equal(result.gradWeight.buffer.destroyed, false);
    assert.equal(result.gradBias.buffer.destroyed, false);

    releaseBuffer(result.gradInput.buffer);
    releaseBuffer(result.gradWeight.buffer);
    releaseBuffer(result.gradBias.buffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 2. runLayerNormBackward rejecting onSubmittedWorkDone destroys uniform without unhandledRejection.
  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
    resetRuntime(device);
    const { input, weight, gradOutput } = makeInputs();
    const result = await runLayerNormBackward(input, weight, gradOutput, baseOptions());

    done.reject(new Error('device lost during submit'));
    await flushMicrotasks();
    assert.equal(device.uniformBuffers[0].destroyed, true);
    assert.equal(unhandledRejections.length, 0);

    releaseBuffer(result.gradInput.buffer);
    releaseBuffer(result.gradWeight.buffer);
    releaseBuffer(result.gradBias.buffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 3. runLayerNormBackward pre-dispatch failures with never-resolving onSubmittedWorkDone:
  //    all acquired owned buffers are released and any created uniform is destroyed immediately.
  {
    const neverDone = () => new Promise(() => {});
    for (const [label, opts, pattern, expectUniform] of [
      ['acquire_output_throw', { throwOnStorageBufferAt: 1 }, /storage createBuffer failed at 1/, false],
      ['acquire_weight_grad_throw', { throwOnStorageBufferAt: 2 }, /storage createBuffer failed at 2/, false],
      ['acquire_bias_grad_throw', { throwOnStorageBufferAt: 3 }, /storage createBuffer failed at 3/, false],
      ['write_weight_grad_throw', { throwOnWriteBufferAt: 1 }, /queue\.writeBuffer failed at 1/, false],
      ['write_bias_grad_throw', { throwOnWriteBufferAt: 2 }, /queue\.writeBuffer failed at 2/, false],
      ['pipeline_throw', { throwOnPipelineAt: 1 }, /createComputePipelineAsync failed at 1/, false],
      ['uniform_create_throw', { throwOnUniformBufferAt: 1 }, /uniform createBuffer failed at 1/, false],
      ['bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, true],
    ]) {
      const device = createFakeDevice({ onSubmittedWorkDone: neverDone, ...opts });
      resetRuntime(device);
      const { input, weight, gradOutput } = makeInputs();
      await assert.rejects(() => runLayerNormBackward(input, weight, gradOutput, baseOptions()), pattern);
      assert.equal(
        getBufferPool().getStats().activeBuffers,
        0,
        `${label}: owned buffers must be released on failure`
      );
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

  // 4. runLayerNormBackward dispatch failures release owned buffers immediately and defer uniform destroy.
  for (const [label, opts, pattern] of [
    ['dispatch_encoder_throw', { throwOnCommandEncoderAt: 1 }, /createCommandEncoder failed at 1/],
    ['dispatch_submit_throw', { throwOnQueueSubmitAt: 1 }, /queue\.submit failed at 1/],
  ]) {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise, ...opts });
    resetRuntime(device);
    const { input, weight, gradOutput } = makeInputs();
    await assert.rejects(() => runLayerNormBackward(input, weight, gradOutput, baseOptions()), pattern);
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      `${label}: owned output/grad buffers must be released on dispatch failure`
    );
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

  // 5. runLayerNormBackward preserves caller-provided output/gradWeight/gradBias buffers on failure.
  for (const [label, failureOpts, pattern, provideMask] of [
    ['caller_all_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, [true, true, true]],
    ['caller_all_submit_throw', { throwOnQueueSubmitAt: 1 }, /queue\.submit failed at 1/, [true, true, true]],
    ['caller_output_only_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, [true, false, false]],
    ['caller_weight_only_submit_throw', { throwOnQueueSubmitAt: 1 }, /queue\.submit failed at 1/, [false, true, false]],
    ['caller_bias_only_pipeline_throw', { throwOnPipelineAt: 1 }, /createComputePipelineAsync failed at 1/, [false, false, true]],
    ['caller_output_partial_acquire_throw', { throwOnStorageBufferAt: 2 }, /storage createBuffer failed at 2/, [true, false, false]],
  ]) {
    const device = createFakeDevice(failureOpts);
    resetRuntime(device);
    const { input, weight, gradOutput } = makeInputs();
    const callerOut = provideMask[0]
      ? new FakeBuffer({ label: 'caller_out', size: 4 * 16 * 4, usage: GPUBufferUsage.STORAGE })
      : null;
    const callerWeight = provideMask[1]
      ? new FakeBuffer({ label: 'caller_weight', size: 16 * 4, usage: GPUBufferUsage.STORAGE })
      : null;
    const callerBias = provideMask[2]
      ? new FakeBuffer({ label: 'caller_bias', size: 16 * 4, usage: GPUBufferUsage.STORAGE })
      : null;

    await assert.rejects(
      () => runLayerNormBackward(
        input,
        weight,
        gradOutput,
        baseOptions({
          outputBuffer: callerOut,
          gradWeightBuffer: callerWeight,
          gradBiasBuffer: callerBias,
        })
      ),
      pattern
    );
    await flushMicrotasks();

    assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: owned buffers must be released`);
    if (callerOut) assert.equal(callerOut.destroyed, false, `${label}: caller outputBuffer must not be released`);
    if (callerWeight) assert.equal(callerWeight.destroyed, false, `${label}: caller gradWeightBuffer must not be released`);
    if (callerBias) assert.equal(callerBias.destroyed, false, `${label}: caller gradBiasBuffer must not be released`);
    for (const uniform of device.uniformBuffers) {
      assert.equal(uniform.destroyed, true, `${label}: uniformBuffer must be destroyed`);
    }
    resetRuntime();
  }

  // 6. recordLayerNormBackward success: recorder-owned uniform untouched, caller owns outputs.
  {
    const device = createFakeDevice();
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'layernorm_bwd_ok');
    const { input, weight, gradOutput } = makeInputs();
    const result = await recordLayerNormBackward(recorder, input, weight, gradOutput, baseOptions());
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, false, 'recorder-owned uniform must stay alive');
    assert.equal(getBufferPool().getStats().activeBuffers, 3);
    assert.equal(recorder.getStats().pooledBufferCount, 0);

    releaseBuffer(result.gradInput.buffer);
    releaseBuffer(result.gradWeight.buffer);
    releaseBuffer(result.gradBias.buffer);
    recorder.abort();
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 7. recordLayerNormBackward pre-clearBuffer failures release owned buffers immediately (not tracked).
  for (const [label, opts, pattern] of [
    ['record_acquire_output_throw', { throwOnStorageBufferAt: 1 }, /storage createBuffer failed at 1/],
    ['record_acquire_weight_grad_throw', { throwOnStorageBufferAt: 2 }, /storage createBuffer failed at 2/],
    ['record_acquire_bias_grad_throw', { throwOnStorageBufferAt: 3 }, /storage createBuffer failed at 3/],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const recorder = new CommandRecorder(device, label);
    const { input, weight, gradOutput } = makeInputs();
    await assert.rejects(() => recordLayerNormBackward(recorder, input, weight, gradOutput, baseOptions()), pattern);
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      `${label}: buffers not yet referenced by encoder must be released immediately`
    );
    assert.equal(recorder.getStats().pooledBufferCount, 0, `${label}: nothing should be tracked`);
    recorder.abort();
    resetRuntime();
  }

  // 8. recordLayerNormBackward failures at/after clearBuffer track cleared owned buffers and
  //    release unreferenced outputBuf immediately, leaving recorder-owned uniform untouched.
  for (const [label, opts, pattern, expectedTracked, expectUniform] of [
    ['record_clear_weight_throw', { throwOnClearBufferAt: 1 }, /encoder\.clearBuffer failed at 1/, 1, false],
    ['record_clear_bias_throw', { throwOnClearBufferAt: 2 }, /encoder\.clearBuffer failed at 2/, 2, false],
    ['record_pipeline_throw', { throwOnPipelineAt: 1 }, /createComputePipelineAsync failed at 1/, 2, false],
    ['record_uniform_throw', { throwOnUniformBufferAt: 1 }, /uniform createBuffer failed at 1/, 2, false],
    ['record_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, 2, true],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const recorder = new CommandRecorder(device, label);
    const { input, weight, gradOutput } = makeInputs();
    await assert.rejects(() => recordLayerNormBackward(recorder, input, weight, gradOutput, baseOptions()), pattern);
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      expectedTracked,
      `${label}: only encoder-referenced owned buffers stay active until recorder aborts or submits`
    );
    assert.equal(
      recorder.getStats().pooledBufferCount,
      expectedTracked,
      `${label}: encoder-referenced owned buffers must be tracked by recorder`
    );
    assert.equal(device.uniformBuffers.length, expectUniform ? 1 : 0);
    if (expectUniform) {
      assert.equal(
        device.uniformBuffers[0].destroyed,
        false,
        `${label}: recorder-owned uniformBuffer must remain untouched`
      );
    }
    recorder.abort();
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      `${label}: tracked buffers must be released when recorder aborts`
    );
    resetRuntime();
  }

  // 9. recordLayerNormBackward failure during recordDispatch tracks all 3 owned buffers until
  //    submitted GPU work completes (or recorder aborts).
  for (const [label, opts, pattern] of [
    ['record_dispatch_begin_pass_throw', { throwOnBeginComputePassAt: 1 }, /beginComputePass failed at 1/],
    ['record_dispatch_workgroups_throw', { throwOnDispatchWorkgroupsAt: 1 }, /dispatchWorkgroups failed at 1/],
  ]) {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise, ...opts });
    resetRuntime(device);
    const recorder = new CommandRecorder(device, label);
    const { input, weight, gradOutput } = makeInputs();
    await assert.rejects(() => recordLayerNormBackward(recorder, input, weight, gradOutput, baseOptions()), pattern);
    assert.equal(getBufferPool().getStats().activeBuffers, 3, `${label}: all 3 owned buffers stay active`);
    assert.equal(recorder.getStats().pooledBufferCount, 3, `${label}: all 3 owned buffers tracked by recorder`);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, false, `${label}: recorder-owned uniform untouched`);

    recorder.submit();
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      3,
      `${label}: tracked buffers must remain active while submitted recorder work is pending`
    );
    done.resolve();
    await flushMicrotasks();
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      `${label}: tracked buffers must be released once submitted recorder work completes`
    );
    assert.equal(device.uniformBuffers[0].destroyed, false);
    resetRuntime();
  }

  // 10. recordLayerNormBackward preserves caller-provided buffers on failure (neither released nor tracked).
  for (const [label, opts, pattern, provideMask, expectedTracked] of [
    ['record_caller_all_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, [true, true, true], 0],
    ['record_caller_all_dispatch_throw', { throwOnDispatchWorkgroupsAt: 1 }, /dispatchWorkgroups failed at 1/, [true, true, true], 0],
    ['record_caller_weight_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, [false, true, false], 1],
    ['record_caller_output_dispatch_throw', { throwOnDispatchWorkgroupsAt: 1 }, /dispatchWorkgroups failed at 1/, [true, false, false], 2],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const recorder = new CommandRecorder(device, label);
    const { input, weight, gradOutput } = makeInputs();
    const callerOut = provideMask[0]
      ? new FakeBuffer({ label: 'caller_out', size: 4 * 16 * 4, usage: GPUBufferUsage.STORAGE })
      : null;
    const callerWeight = provideMask[1]
      ? new FakeBuffer({ label: 'caller_weight', size: 16 * 4, usage: GPUBufferUsage.STORAGE })
      : null;
    const callerBias = provideMask[2]
      ? new FakeBuffer({ label: 'caller_bias', size: 16 * 4, usage: GPUBufferUsage.STORAGE })
      : null;

    await assert.rejects(
      () => recordLayerNormBackward(
        recorder,
        input,
        weight,
        gradOutput,
        baseOptions({
          outputBuffer: callerOut,
          gradWeightBuffer: callerWeight,
          gradBiasBuffer: callerBias,
        })
      ),
      pattern
    );

    assert.equal(recorder.getStats().pooledBufferCount, expectedTracked, `${label}: tracked buffer count`);
    assert.equal(getBufferPool().getStats().activeBuffers, expectedTracked, `${label}: active buffer count`);
    recorder.abort();
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: tracked owned buffers released on abort`);
    if (callerOut) assert.equal(callerOut.destroyed, false, `${label}: caller outputBuffer untouched`);
    if (callerWeight) assert.equal(callerWeight.destroyed, false, `${label}: caller gradWeightBuffer untouched`);
    if (callerBias) assert.equal(callerBias.destroyed, false, `${label}: caller gradBiasBuffer untouched`);
    assert.equal(device.uniformBuffers.length, 1);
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

console.log('layernorm-backward-cleanup.test: ok');
