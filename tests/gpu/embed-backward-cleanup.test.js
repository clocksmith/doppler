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
  runEmbedBackward,
  recordEmbedBackward,
} = await import('../../src/gpu/kernels/backward/embed_backward.js');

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
  throwOnClearBufferAt = null,
  throwOnBeginComputePassAt = null,
  throwOnSetPipelineAt = null,
  throwOnSetBindGroupAt = null,
  throwOnDispatchWorkgroupsAt = null,
  throwOnPassEndAt = null,
  throwOnEncoderFinishAt = null,
  throwOnQueueSubmitAt = null,
} = {}) {
  const uniformBuffers = [];
  let storageBufferCount = 0;
  let uniformBufferCount = 0;
  let pipelineCount = 0;
  let bindGroupCount = 0;
  let encoderCount = 0;
  let clearBufferCount = 0;
  let computePassCount = 0;
  let setPipelineCount = 0;
  let setBindGroupCount = 0;
  let dispatchCount = 0;
  let passEndCount = 0;
  let finishCount = 0;
  let submitCount = 0;

  return {
    uniformBuffers,
    get passEndCount() {
      return passEndCount;
    },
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
            setPipeline() {
              setPipelineCount += 1;
              if (setPipelineCount === throwOnSetPipelineAt) {
                throw new Error(`pass.setPipeline failed at ${setPipelineCount}`);
              }
            },
            setBindGroup() {
              setBindGroupCount += 1;
              if (setBindGroupCount === throwOnSetBindGroupAt) {
                throw new Error(`pass.setBindGroup failed at ${setBindGroupCount}`);
              }
            },
            dispatchWorkgroups() {
              dispatchCount += 1;
              if (dispatchCount === throwOnDispatchWorkgroupsAt) {
                throw new Error(`pass.dispatchWorkgroups failed at ${dispatchCount}`);
              }
            },
            end() {
              passEndCount += 1;
              if (passEndCount === throwOnPassEndAt) {
                throw new Error(`pass.end failed at ${passEndCount}`);
              }
            },
          };
        },
        finish() {
          finishCount += 1;
          if (finishCount === throwOnEncoderFinishAt) {
            throw new Error(`encoder.finish failed at ${finishCount}`);
          }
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
  const indices = createTensor(
    new FakeBuffer({ label: 'indices', size: numTokens * 4, usage: GPUBufferUsage.STORAGE }),
    'u32',
    [numTokens],
    'indices'
  );
  const gradOutput = createTensor(
    new FakeBuffer({ label: 'grad_output', size: numTokens * hiddenSize * 4, usage: GPUBufferUsage.STORAGE }),
    'f32',
    [numTokens, hiddenSize],
    'grad_output'
  );
  return { indices, gradOutput };
}

function baseOptions(overrides = {}) {
  return {
    numTokens: 4,
    hiddenSize: 16,
    vocabSize: 32,
    ...overrides,
  };
}

const unhandledRejections = [];
const onUnhandledRejection = (reason) => {
  unhandledRejections.push(reason);
};
process.on('unhandledRejection', onUnhandledRejection);

try {
  // 1. runEmbedBackward success: uniform stays alive until onSubmittedWorkDone resolves,
  //    caller owns returned output buffer.
  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
    resetRuntime(device);
    const { indices, gradOutput } = makeInputs();
    const result = await runEmbedBackward(indices, gradOutput, baseOptions());

    assert.equal(device.passEndCount, 1);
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

  // 2. runEmbedBackward rejecting onSubmittedWorkDone destroys uniform without unhandledRejection.
  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
    resetRuntime(device);
    const { indices, gradOutput } = makeInputs();
    const result = await runEmbedBackward(indices, gradOutput, baseOptions());

    done.reject(new Error('device lost during submit'));
    await flushMicrotasks();
    assert.equal(device.uniformBuffers[0].destroyed, true);
    assert.equal(unhandledRejections.length, 0);

    releaseBuffer(result.buffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 3. runEmbedBackward pre-submit failures with never-resolving onSubmittedWorkDone:
  //    outputBuf is released, uniformBuffer (if created) is destroyed immediately,
  //    and any opened compute pass is closed via pass.end().
  {
    const neverDone = () => new Promise(() => {});
    for (const [label, opts, pattern, expectUniform, expectPassEndCount] of [
      ['acquire_throw', { throwOnStorageBufferAt: 1 }, /storage createBuffer failed at 1/, false, 0],
      ['pipeline_throw', { throwOnPipelineAt: 1 }, /createComputePipelineAsync failed at 1/, false, 0],
      ['uniform_throw', { throwOnUniformBufferAt: 1 }, /uniform createBuffer failed at 1/, false, 0],
      ['bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, true, 0],
      ['encoder_throw', { throwOnCommandEncoderAt: 1 }, /createCommandEncoder failed at 1/, true, 0],
      ['clear_buffer_throw', { throwOnClearBufferAt: 1 }, /encoder\.clearBuffer failed at 1/, true, 0],
      ['begin_pass_throw', { throwOnBeginComputePassAt: 1 }, /beginComputePass failed at 1/, true, 0],
      ['set_pipeline_throw', { throwOnSetPipelineAt: 1 }, /pass\.setPipeline failed at 1/, true, 1],
      ['set_bindgroup_throw', { throwOnSetBindGroupAt: 1 }, /pass\.setBindGroup failed at 1/, true, 1],
      ['dispatch_throw', { throwOnDispatchWorkgroupsAt: 1 }, /pass\.dispatchWorkgroups failed at 1/, true, 1],
      ['pass_end_throw', { throwOnPassEndAt: 1 }, /pass\.end failed at 1/, true, 1],
      ['encoder_finish_throw', { throwOnEncoderFinishAt: 1 }, /encoder\.finish failed at 1/, true, 1],
      [
        'set_pipeline_and_pass_end_throw_preserves_original',
        { throwOnSetPipelineAt: 1, throwOnPassEndAt: 1 },
        /pass\.setPipeline failed at 1/,
        true,
        1,
      ],
    ]) {
      const device = createFakeDevice({ onSubmittedWorkDone: neverDone, ...opts });
      resetRuntime(device);
      const { indices, gradOutput } = makeInputs();
      await assert.rejects(() => runEmbedBackward(indices, gradOutput, baseOptions()), pattern);
      assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: owned outputBuf must be released`);
      assert.equal(device.passEndCount, expectPassEndCount, `${label}: pass.end count`);
      assert.equal(device.uniformBuffers.length, expectUniform ? 1 : 0);
      if (expectUniform) {
        assert.equal(
          device.uniformBuffers[0].destroyed,
          true,
          `${label}: pre-submit uniformBuffer must be destroyed immediately`
        );
      }
      resetRuntime();
    }
  }

  // 4. runEmbedBackward queue.submit failure releases owned outputBuf immediately and defers uniform destroy.
  {
    const done = createDeferred();
    const device = createFakeDevice({
      onSubmittedWorkDone: () => done.promise,
      throwOnQueueSubmitAt: 1,
    });
    resetRuntime(device);
    const { indices, gradOutput } = makeInputs();
    await assert.rejects(
      () => runEmbedBackward(indices, gradOutput, baseOptions()),
      /queue\.submit failed at 1/
    );
    assert.equal(device.passEndCount, 1);
    assert.equal(getBufferPool().getStats().activeBuffers, 0, 'owned outputBuf must be released on submit failure');
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      false,
      'uniformBuffer must stay alive while onSubmittedWorkDone is pending'
    );
    done.resolve();
    await flushMicrotasks();
    assert.equal(
      device.uniformBuffers[0].destroyed,
      true,
      'uniformBuffer must be destroyed after onSubmittedWorkDone resolves'
    );
    resetRuntime();
  }

  // 5. runEmbedBackward preserves caller-provided outputBuffer on pre-submit and submit failures.
  for (const [label, opts, pattern] of [
    ['caller_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/],
    ['caller_dispatch_throw', { throwOnDispatchWorkgroupsAt: 1 }, /pass\.dispatchWorkgroups failed at 1/],
    ['caller_submit_throw', { throwOnQueueSubmitAt: 1 }, /queue\.submit failed at 1/],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const { indices, gradOutput } = makeInputs();
    const callerOut = new FakeBuffer({ label: 'caller_out', size: 32 * 16 * 4, usage: GPUBufferUsage.STORAGE });
    await assert.rejects(
      () => runEmbedBackward(indices, gradOutput, baseOptions({ outputBuffer: callerOut })),
      pattern
    );
    await flushMicrotasks();
    assert.equal(callerOut.destroyed, false, `${label}: caller outputBuffer must not be released`);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, true, `${label}: uniformBuffer must be destroyed`);
    resetRuntime();
  }

  // 6. recordEmbedBackward success: recorder-owned uniform untouched, caller owns returned output.
  {
    const device = createFakeDevice();
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'embed_bwd_ok');
    const { indices, gradOutput } = makeInputs();
    const result = await recordEmbedBackward(recorder, indices, gradOutput, baseOptions());
    assert.equal(device.passEndCount, 1);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, false, 'recorder-owned uniform must stay alive');
    assert.equal(getBufferPool().getStats().activeBuffers, 1);
    assert.equal(recorder.getStats().pooledBufferCount, 0);

    releaseBuffer(result.buffer);
    recorder.abort();
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 7. recordEmbedBackward failures BEFORE clearBuffer release owned outputBuf immediately (not tracked).
  for (const [label, opts, pattern, expectUniform] of [
    ['record_pipeline_throw', { throwOnPipelineAt: 1 }, /createComputePipelineAsync failed at 1/, false],
    ['record_uniform_throw', { throwOnUniformBufferAt: 1 }, /uniform createBuffer failed at 1/, false],
    ['record_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, true],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const recorder = new CommandRecorder(device, label);
    const { indices, gradOutput } = makeInputs();
    await assert.rejects(() => recordEmbedBackward(recorder, indices, gradOutput, baseOptions()), pattern);
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      `${label}: outputBuf not yet touched by encoder must be released immediately`
    );
    assert.equal(recorder.getStats().pooledBufferCount, 0, `${label}: nothing should be tracked`);
    assert.equal(device.uniformBuffers.length, expectUniform ? 1 : 0);
    if (expectUniform) {
      assert.equal(
        device.uniformBuffers[0].destroyed,
        false,
        `${label}: recorder-owned uniformBuffer must remain untouched`
      );
    }
    recorder.abort();
    resetRuntime();
  }

  // 8. recordEmbedBackward failures at/after clearBuffer and inside compute pass close the pass,
  //    track owned outputBuf via recorder.trackTemporaryBuffer, and leave recorder-owned uniform untouched.
  for (const [label, opts, pattern, expectPassEndCount] of [
    ['record_clear_throw', { throwOnClearBufferAt: 1 }, /encoder\.clearBuffer failed at 1/, 0],
    ['record_begin_pass_throw', { throwOnBeginComputePassAt: 1 }, /beginComputePass failed at 1/, 0],
    ['record_set_pipeline_throw', { throwOnSetPipelineAt: 1 }, /pass\.setPipeline failed at 1/, 1],
    ['record_set_bindgroup_throw', { throwOnSetBindGroupAt: 1 }, /pass\.setBindGroup failed at 1/, 1],
    ['record_dispatch_throw', { throwOnDispatchWorkgroupsAt: 1 }, /pass\.dispatchWorkgroups failed at 1/, 1],
    [
      'record_dispatch_and_pass_end_throw_preserves_original',
      { throwOnDispatchWorkgroupsAt: 1, throwOnPassEndAt: 1 },
      /pass\.dispatchWorkgroups failed at 1/,
      1,
    ],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const recorder = new CommandRecorder(device, label);
    const { indices, gradOutput } = makeInputs();
    await assert.rejects(() => recordEmbedBackward(recorder, indices, gradOutput, baseOptions()), pattern);
    assert.equal(device.passEndCount, expectPassEndCount, `${label}: pass.end count`);
    assert.equal(getBufferPool().getStats().activeBuffers, 1, `${label}: outputBuf stays active until abort/submit`);
    assert.equal(recorder.getStats().pooledBufferCount, 1, `${label}: outputBuf tracked by recorder`);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, false, `${label}: recorder-owned uniform untouched`);

    recorder.abort();
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `${label}: tracked outputBuf released on abort`);
    resetRuntime();
  }

  // 9. recordEmbedBackward failure caught and recorder submitted anyway:
  //    tracked outputBuf stays active until submitted GPU work completes.
  {
    const done = createDeferred();
    const device = createFakeDevice({
      onSubmittedWorkDone: () => done.promise,
      throwOnDispatchWorkgroupsAt: 1,
    });
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'embed_bwd_partial_submit');
    const { indices, gradOutput } = makeInputs();
    await assert.rejects(
      () => recordEmbedBackward(recorder, indices, gradOutput, baseOptions()),
      /pass\.dispatchWorkgroups failed at 1/
    );
    assert.equal(device.passEndCount, 1);
    assert.equal(getBufferPool().getStats().activeBuffers, 1);
    assert.equal(recorder.getStats().pooledBufferCount, 1);

    recorder.submit();
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      1,
      'tracked outputBuf must remain active while submitted recorder work is pending'
    );
    done.resolve();
    await flushMicrotasks();
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      'tracked outputBuf must be released once submitted recorder work completes'
    );
    assert.equal(device.uniformBuffers[0].destroyed, false);
    resetRuntime();
  }

  // 10. recordEmbedBackward preserves caller-provided outputBuffer on failure (neither released nor tracked).
  for (const [label, opts, pattern, expectPassEndCount] of [
    ['record_caller_bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, 0],
    ['record_caller_clear_throw', { throwOnClearBufferAt: 1 }, /encoder\.clearBuffer failed at 1/, 0],
    ['record_caller_dispatch_throw', { throwOnDispatchWorkgroupsAt: 1 }, /pass\.dispatchWorkgroups failed at 1/, 1],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    const recorder = new CommandRecorder(device, label);
    const { indices, gradOutput } = makeInputs();
    const callerOut = new FakeBuffer({ label: 'caller_out', size: 32 * 16 * 4, usage: GPUBufferUsage.STORAGE });
    await assert.rejects(
      () => recordEmbedBackward(recorder, indices, gradOutput, baseOptions({ outputBuffer: callerOut })),
      pattern
    );
    assert.equal(device.passEndCount, expectPassEndCount, `${label}: pass.end count`);
    assert.equal(recorder.getStats().pooledBufferCount, 0, `${label}: caller outputBuffer must not be tracked`);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    recorder.abort();
    assert.equal(callerOut.destroyed, false, `${label}: caller outputBuffer must not be destroyed`);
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

console.log('embed-backward-cleanup.test: ok');
