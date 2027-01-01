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
  runMatmulBackwardDx,
  recordMatmulBackwardDx,
  runMatmulTransposeA,
  recordMatmulTransposeA,
} = await import('../../src/gpu/kernels/backward/matmul.js');
const {
  runMatmulBackward,
  recordMatmulBackward,
} = await import('../../src/gpu/kernels/backward/matmul_backward.js');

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
  throwOnQueueSubmitAt = null,
} = {}) {
  const uniformBuffers = [];
  let storageBufferCount = 0;
  let uniformBufferCount = 0;
  let writeBufferCount = 0;
  let pipelineCount = 0;
  let bindGroupCount = 0;
  let encoderCount = 0;
  let submitCount = 0;

  return {
    uniformBuffers,
    lost: new Promise(() => {}),
    features: new Set(['shader-f16', 'subgroups']),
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

function makeTensor(shape, label, dtype = 'f32') {
  const count = shape.reduce((a, b) => a * b, 1);
  const bytes = dtype === 'f16' ? count * 2 : count * 4;
  return createTensor(
    new FakeBuffer({ label, size: bytes, usage: GPUBufferUsage.STORAGE }),
    dtype,
    shape,
    label
  );
}

const unhandledRejections = [];
const onUnhandledRejection = (reason) => {
  unhandledRejections.push(reason);
};
process.on('unhandledRejection', onUnhandledRejection);

try {
  // 1. Validation failures in executeMatmulBackwardDx must not leave pooled buffers unreleased.
  for (const [label, weightDtype, transposeB, pattern] of [
    ['unsupported_dtype', 'int8', false, /does not support weight dtype/],
    ['q4k_transpose_false', 'q4k', false, /requires transposeB=true/],
  ]) {
    const device = createFakeDevice();
    resetRuntime(device);
    const dY = makeTensor([2, 4], 'dY');
    const W = makeTensor([4, 3], 'W', weightDtype);
    await assert.rejects(
      () => runMatmulBackwardDx(dY, W, 2, 3, 4, { transposeB }),
      pattern
    );
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      `${label}: validation throw must leave zero active pool buffers`
    );
    assert.equal(device.uniformBuffers.length, 0);
    resetRuntime();
  }

  // 2. runMatmulBackwardDx & runMatmulTransposeA success paths:
  //    uniform stays alive until onSubmittedWorkDone settles (resolved or rejected),
  //    and caller owns the returned output buffer.
  for (const [label, invoke] of [
    ['runMatmulBackwardDx', () => runMatmulBackwardDx(makeTensor([2, 4], 'dY'), makeTensor([3, 4], 'W'), 2, 3, 4)],
    ['runMatmulTransposeA', () => runMatmulTransposeA(makeTensor([2, 3], 'A'), makeTensor([2, 4], 'B'), 3, 4, 2)],
  ]) {
    // Resolved onSubmittedWorkDone
    {
      const done = createDeferred();
      const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
      resetRuntime(device);
      const out = await invoke();
      assert.equal(device.uniformBuffers.length, 1);
      assert.equal(
        device.uniformBuffers[0].destroyed,
        false,
        `${label}: uniformBuffer must stay alive while onSubmittedWorkDone is pending`
      );
      assert.equal(out.buffer.destroyed, false);
      assert.equal(getBufferPool().getStats().activeBuffers, 1);

      done.resolve();
      await flushMicrotasks();
      assert.equal(
        device.uniformBuffers[0].destroyed,
        true,
        `${label}: uniformBuffer must be destroyed after onSubmittedWorkDone resolves`
      );
      releaseBuffer(out.buffer);
      assert.equal(getBufferPool().getStats().activeBuffers, 0);
      resetRuntime();
    }

    // Rejected onSubmittedWorkDone
    {
      const done = createDeferred();
      const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise });
      resetRuntime(device);
      const out = await invoke();
      assert.equal(device.uniformBuffers[0].destroyed, false);
      done.reject(new Error('device lost during submit'));
      await flushMicrotasks();
      assert.equal(device.uniformBuffers[0].destroyed, true);
      assert.equal(unhandledRejections.length, 0);
      releaseBuffer(out.buffer);
      assert.equal(getBufferPool().getStats().activeBuffers, 0);
      resetRuntime();
    }
  }

  // 3. runMatmulBackwardDx & runMatmulTransposeA pre-dispatch failures with never-resolving onSubmittedWorkDone:
  //    uniform destroyed immediately and kernel-acquired outputBuf released.
  {
    const neverDone = () => new Promise(() => {});
    for (const [fnLabel, invoke] of [
      ['runMatmulBackwardDx', (opts) => runMatmulBackwardDx(makeTensor([2, 4], 'dY'), makeTensor([3, 4], 'W'), 2, 3, 4, opts)],
      ['runMatmulTransposeA', (opts) => runMatmulTransposeA(makeTensor([2, 3], 'A'), makeTensor([2, 4], 'B'), 3, 4, 2, opts)],
    ]) {
      for (const [caseLabel, devOpts, pattern, expectUniform] of [
        ['pipeline_throw', { throwOnPipelineAt: 1 }, /createComputePipelineAsync failed at 1/, 0],
        ['uniform_create_throw', { throwOnUniformBufferAt: 1 }, /uniform createBuffer failed at 1/, 0],
        ['uniform_write_throw', { throwOnWriteBufferAt: 1 }, /writeBuffer failed at 1/, 1],
        ['bindgroup_throw', { throwOnBindGroupAt: 1 }, /createBindGroup failed at 1/, 1],
      ]) {
        const device = createFakeDevice({ onSubmittedWorkDone: neverDone, ...devOpts });
        resetRuntime(device);
        await assert.rejects(() => invoke({}), pattern);
        assert.equal(
          getBufferPool().getStats().activeBuffers,
          0,
          `${fnLabel}/${caseLabel}: kernel-acquired outputBuf must be released on failure`
        );
        assert.equal(device.uniformBuffers.length, expectUniform);
        for (const uniform of device.uniformBuffers) {
          assert.equal(
            uniform.destroyed,
            true,
            `${fnLabel}/${caseLabel}: pre-dispatch uniformBuffer must be destroyed immediately`
          );
        }
        resetRuntime();
      }

      // Caller-provided outputBuffer stays untouched on failure
      {
        const device = createFakeDevice({ onSubmittedWorkDone: neverDone, throwOnBindGroupAt: 1 });
        resetRuntime(device);
        const callerOut = new FakeBuffer({ label: 'caller_out', size: 64, usage: GPUBufferUsage.STORAGE });
        await assert.rejects(() => invoke({ outputBuffer: callerOut }), /createBindGroup failed at 1/);
        assert.equal(callerOut.destroyed, false, `${fnLabel}: caller-provided outputBuffer must stay intact`);
        assert.equal(getBufferPool().getStats().activeBuffers, 0);
        assert.equal(device.uniformBuffers.length, 1);
        assert.equal(device.uniformBuffers[0].destroyed, true);
        resetRuntime();
      }

      // Dispatch failures (createCommandEncoder / queue.submit): defer uniform destroy via destroyAfterSubmit
      for (const [caseLabel, devOpts, pattern] of [
        ['encoder_throw', { throwOnCommandEncoderAt: 1 }, /createCommandEncoder failed at 1/],
        ['submit_throw', { throwOnQueueSubmitAt: 1 }, /queue\.submit failed at 1/],
      ]) {
        const done = createDeferred();
        const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise, ...devOpts });
        resetRuntime(device);
        await assert.rejects(() => invoke({}), pattern);
        assert.equal(
          getBufferPool().getStats().activeBuffers,
          0,
          `${fnLabel}/${caseLabel}: outputBuf must be released on dispatch failure`
        );
        assert.equal(device.uniformBuffers.length, 1);
        assert.equal(
          device.uniformBuffers[0].destroyed,
          false,
          `${fnLabel}/${caseLabel}: uniformBuffer must stay alive while onSubmittedWorkDone is pending`
        );
        done.resolve();
        await flushMicrotasks();
        assert.equal(
          device.uniformBuffers[0].destroyed,
          true,
          `${fnLabel}/${caseLabel}: uniformBuffer must be destroyed after onSubmittedWorkDone resolves`
        );
        resetRuntime();
      }
    }
  }

  // 4. recordMatmulBackwardDx & recordMatmulTransposeA failures:
  //    kernel-acquired outputBuf is handed to recorder.trackTemporaryBuffer (active until abort/submit),
  //    caller outputBuffer stays untouched, and recorder-owned uniform is never destroyed.
  for (const [fnLabel, invoke] of [
    ['recordMatmulBackwardDx', (rec, opts) => recordMatmulBackwardDx(rec, makeTensor([2, 4], 'dY'), makeTensor([3, 4], 'W'), 2, 3, 4, opts)],
    ['recordMatmulTransposeA', (rec, opts) => recordMatmulTransposeA(rec, makeTensor([2, 3], 'A'), makeTensor([2, 4], 'B'), 3, 4, 2, opts)],
  ]) {
    {
      const device = createFakeDevice({ throwOnBindGroupAt: 1 });
      resetRuntime(device);
      const recorder = new CommandRecorder(device, `${fnLabel}_fail`);
      await assert.rejects(() => invoke(recorder, {}), /createBindGroup failed at 1/);
      assert.equal(
        getBufferPool().getStats().activeBuffers,
        1,
        `${fnLabel}: acquired outputBuf must stay active until recorder aborts or submits`
      );
      assert.equal(recorder.getStats().pooledBufferCount, 1);
      assert.equal(device.uniformBuffers.length, 1);
      assert.equal(device.uniformBuffers[0].destroyed, false, `${fnLabel}: recorder-owned uniform must stay alive`);
      recorder.abort();
      assert.equal(getBufferPool().getStats().activeBuffers, 0);
      resetRuntime();
    }

    {
      const device = createFakeDevice({ throwOnBindGroupAt: 1 });
      resetRuntime(device);
      const recorder = new CommandRecorder(device, `${fnLabel}_caller`);
      const callerOut = new FakeBuffer({ label: 'caller_rec_out', size: 64, usage: GPUBufferUsage.STORAGE });
      await assert.rejects(() => invoke(recorder, { outputBuffer: callerOut }), /createBindGroup failed at 1/);
      assert.equal(callerOut.destroyed, false);
      assert.equal(recorder.getStats().pooledBufferCount, 0);
      recorder.abort();
      assert.equal(getBufferPool().getStats().activeBuffers, 0);
      resetRuntime();
    }
  }

  // 5. runMatmulBackward second-step failure releases gradInput.buffer immediately.
  for (const [label, devOpts, pattern] of [
    ['second_acquire_throw', { throwOnStorageBufferAt: 2 }, /storage createBuffer failed at 2/],
    ['second_bindgroup_throw', { throwOnBindGroupAt: 2 }, /createBindGroup failed at 2/],
  ]) {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise, ...devOpts });
    resetRuntime(device);
    await assert.rejects(
      () => runMatmulBackward(
        makeTensor([2, 3], 'X'),
        makeTensor([3, 4], 'W'),
        makeTensor([2, 4], 'dY'),
        { M: 2, N: 4, K: 3, transposeB: false }
      ),
      pattern
    );
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      `runMatmulBackward ${label} must release gradInput.buffer`
    );
    done.resolve();
    await flushMicrotasks();
    for (const uniform of device.uniformBuffers) {
      assert.equal(uniform.destroyed, true);
    }
    resetRuntime();
  }

  // 6. recordMatmulBackward second-step failure hands gradInput.buffer to recorder.trackTemporaryBuffer
  //    so the already-recorded gradInput dispatch retains its buffer until abort() or submitted work completes.
  {
    const device = createFakeDevice({ throwOnBindGroupAt: 2 });
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'matmul_bwd_abort');
    await assert.rejects(
      () => recordMatmulBackward(
        recorder,
        makeTensor([2, 3], 'X'),
        makeTensor([3, 4], 'W'),
        makeTensor([2, 4], 'dY'),
        { M: 2, N: 4, K: 3, transposeB: false }
      ),
      /createBindGroup failed at 2/
    );
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      2,
      'recordMatmulBackward failure must keep gradInput and gradWeight buffers active until recorder aborts'
    );
    assert.equal(recorder.getStats().pooledBufferCount, 2);
    recorder.abort();
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  {
    const done = createDeferred();
    const device = createFakeDevice({ onSubmittedWorkDone: () => done.promise, throwOnStorageBufferAt: 2 });
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'matmul_bwd_submit');
    await assert.rejects(
      () => recordMatmulBackward(
        recorder,
        makeTensor([2, 3], 'X'),
        makeTensor([4, 3], 'W'),
        makeTensor([2, 4], 'dY'),
        { M: 2, N: 4, K: 3, transposeB: true }
      ),
      /storage createBuffer failed at 2/
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 1);
    assert.equal(recorder.getStats().pooledBufferCount, 1);

    recorder.submit();
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      1,
      'tracked gradInput.buffer must stay active while submitted recorder work is pending'
    );
    done.resolve();
    await flushMicrotasks();
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      'tracked gradInput.buffer must be released once submitted recorder work completes'
    );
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

console.log('matmul-backward-cleanup.test: ok');
