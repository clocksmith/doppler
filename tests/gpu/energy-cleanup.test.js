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
const { destroyBufferPool, getBufferPool, releaseBuffer } = await import('../../src/memory/buffer-pool.js');
const { clearPipelineCaches } = await import('../../src/gpu/kernels/pipeline-cache.js');
const { clearShaderCaches } = await import('../../src/gpu/kernels/shader-cache.js');
const { createTensor } = await import('../../src/gpu/tensor.js');
const {
  runEnergyEval,
  recordEnergyEval,
  runEnergyQuintelReduce,
  recordEnergyQuintelReduce,
  runEnergyQuintelGrad,
  recordEnergyQuintelGrad,
} = await import('../../src/gpu/kernels/energy.js');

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

function createFakeDevice({
  createBindGroupThrowAt = null,
  throwOnPipeline = false,
  throwOnStorageBufferAt = null,
  throwOnUniformBufferAt = null,
  throwOnWriteBufferAt = null,
} = {}) {
  let createBindGroupCount = 0;
  let storageBufferCount = 0;
  let uniformBufferCount = 0;
  let writeBufferCount = 0;
  const uniformBuffers = [];

  return {
    uniformBuffers,
    lost: new Promise(() => {}),
    queue: {
      submit() {},
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
      writeBuffer() {
        writeBufferCount += 1;
        if (writeBufferCount === throwOnWriteBufferAt) {
          throw new Error(`writeBuffer failed at ${writeBufferCount}`);
        }
      },
    },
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
    createBindGroupLayout() {
      return {};
    },
    createPipelineLayout() {
      return {};
    },
    createShaderModule() {
      return {
        async getCompilationInfo() {
          return { messages: [] };
        },
      };
    },
    async createComputePipelineAsync() {
      if (throwOnPipeline) {
        throw new Error('createComputePipelineAsync failed');
      }
      return {
        getBindGroupLayout() {
          return {};
        },
      };
    },
    createBindGroup() {
      createBindGroupCount += 1;
      if (createBindGroupCount === createBindGroupThrowAt) {
        throw new Error(`createBindGroup failed at ${createBindGroupCount}`);
      }
      return {};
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
    createCommandEncoder() {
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

function createExternalTensor(size, label) {
  const buffer = new FakeBuffer({
    label,
    size: size * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  return createTensor(buffer, 'f32', [size], label);
}

function resetRuntimeState(device = null) {
  destroyBufferPool();
  clearPipelineCaches();
  clearShaderCaches();
  setDevice(device, { platformConfig: null });
  if (device) {
    getBufferPool().configure({ enablePooling: false });
  }
}

function assertPoolIsClean(message) {
  const stats = getBufferPool().getStats();
  assert.equal(stats.activeBuffers, 0, message);
}

try {
  // 1. Existing bind-group and flag validation coverage.
  {
    const device = createFakeDevice({ createBindGroupThrowAt: 1 });
    resetRuntimeState(device);
    const state = createExternalTensor(4, 'state');
    const target = createExternalTensor(4, 'target');

    await assert.rejects(
      () => runEnergyEval(state, target, { count: 4 }),
      /createBindGroup failed at 1/
    );
    assertPoolIsClean('runEnergyEval createBindGroup throw must release owned output');
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, true);
    resetRuntimeState();
  }

  {
    resetRuntimeState(createFakeDevice());
    const state = createExternalTensor(4, 'state');

    await assert.rejects(
      () => runEnergyQuintelReduce(state, { size: 2, rules: { mirrorX: true } }),
      /flags must be resolved before dispatch/
    );
    resetRuntimeState();
  }

  {
    const device = createFakeDevice({ createBindGroupThrowAt: 1 });
    resetRuntimeState(device);
    const state = createExternalTensor(4, 'state');

    await assert.rejects(
      () => runEnergyQuintelReduce(state, { size: 2, flags: 1 }),
      /createBindGroup failed at 1/
    );
    assertPoolIsClean('runEnergyQuintelReduce createBindGroup throw must release owned output');
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, true);
    resetRuntimeState();
  }

  // 2. runEnergyEval: pipeline failure before dispatch must not leave an output buffer unreleased.
  {
    const device = createFakeDevice({ throwOnPipeline: true });
    resetRuntimeState(device);
    const state = createExternalTensor(4, 'state');
    const target = createExternalTensor(4, 'target');

    await assert.rejects(
      () => runEnergyEval(state, target, { count: 4 }),
      /createComputePipelineAsync failed/
    );
    assertPoolIsClean('runEnergyEval pipeline throw must leave zero active pool buffers');
    assert.equal(device.uniformBuffers.length, 0);
    resetRuntimeState();
  }

  // 3. runEnergyEval: uniform creation failure (createBuffer & writeBuffer) must release ownedOutput.
  for (const [label, opts, pattern] of [
    ['uniform_create_throw', { throwOnUniformBufferAt: 1 }, /uniform createBuffer failed at 1/],
    ['uniform_write_throw', { throwOnWriteBufferAt: 1 }, /writeBuffer failed at 1/],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntimeState(device);
    const state = createExternalTensor(4, 'state');
    const target = createExternalTensor(4, 'target');

    await assert.rejects(
      () => runEnergyEval(state, target, { count: 4 }),
      pattern
    );
    assertPoolIsClean(`runEnergyEval ${label} must release owned output`);
    for (const uniform of device.uniformBuffers) {
      assert.equal(uniform.destroyed, true, `runEnergyEval ${label} must destroy any created uniform`);
    }
    resetRuntimeState();
  }

  // 4. runEnergyEval: caller-provided outputBuffer stays untouched on failure and success.
  {
    const device = createFakeDevice({ throwOnUniformBufferAt: 1 });
    resetRuntimeState(device);
    const state = createExternalTensor(4, 'state');
    const target = createExternalTensor(4, 'target');
    const callerOutput = new FakeBuffer({ label: 'caller_eval_out', size: 16, usage: GPUBufferUsage.STORAGE });

    await assert.rejects(
      () => runEnergyEval(state, target, { count: 4, outputBuffer: callerOutput }),
      /uniform createBuffer failed at 1/
    );
    assert.equal(callerOutput.destroyed, false, 'caller-provided outputBuffer must stay intact on failure');
    assertPoolIsClean('caller outputBuffer path must not acquire pool buffers');
    resetRuntimeState();
  }

  {
    const device = createFakeDevice();
    resetRuntimeState(device);
    const state = createExternalTensor(4, 'state');
    const target = createExternalTensor(4, 'target');

    const result = await runEnergyEval(state, target, { count: 4 });
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, true, 'immediate uniform must be destroyed on success');
    assert.equal(result.buffer.destroyed, false, 'returned output buffer must stay live for caller');
    assert.equal(getBufferPool().getStats().activeBuffers, 1);
    releaseBuffer(result.buffer);
    assertPoolIsClean('caller release must return output buffer to pool');
    resetRuntimeState();
  }

  // 5. runEnergyQuintelReduce: acquireBuffer throw after uniform creation must destroy immediate uniform.
  {
    const device = createFakeDevice({ throwOnStorageBufferAt: 1 });
    resetRuntimeState(device);
    const state = createExternalTensor(4, 'state');

    await assert.rejects(
      () => runEnergyQuintelReduce(state, { size: 2, flags: 1 }),
      /storage createBuffer failed at 1/
    );
    assertPoolIsClean('runEnergyQuintelReduce acquireBuffer throw must leave pool clean');
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      true,
      'runEnergyQuintelReduce immediate uniform must be destroyed when acquireBuffer throws'
    );
    resetRuntimeState();
  }

  // 6. runEnergyQuintelGrad: acquireBuffer throw must destroy immediate uniform; bindGroup throw cleans both.
  {
    const device = createFakeDevice({ throwOnStorageBufferAt: 1 });
    resetRuntimeState(device);
    const state = createExternalTensor(4, 'state');

    await assert.rejects(
      () => runEnergyQuintelGrad(state, { size: 2, flags: 1 }),
      /storage createBuffer failed at 1/
    );
    assertPoolIsClean('runEnergyQuintelGrad acquireBuffer throw must leave pool clean');
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      true,
      'runEnergyQuintelGrad immediate uniform must be destroyed when acquireBuffer throws'
    );
    resetRuntimeState();
  }

  {
    const device = createFakeDevice({ createBindGroupThrowAt: 1 });
    resetRuntimeState(device);
    const state = createExternalTensor(4, 'state');
    const callerOutput = new FakeBuffer({ label: 'caller_grad_out', size: 16, usage: GPUBufferUsage.STORAGE });

    await assert.rejects(
      () => runEnergyQuintelGrad(state, { size: 2, flags: 1, outputBuffer: callerOutput }),
      /createBindGroup failed at 1/
    );
    assert.equal(callerOutput.destroyed, false, 'caller-provided grad outputBuffer must stay intact on failure');
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, true);
    assertPoolIsClean();
    resetRuntimeState();
  }

  // 7. Recorded paths must never destroy recorder-owned uniforms on failure or success,
  //    while still releasing kernel-owned outputs on failure.
  for (const [label, fn] of [
    ['recordEnergyEval', (rec, state, target) => recordEnergyEval(rec, state, target, { count: 4 })],
    ['recordEnergyQuintelReduce', (rec, state) => recordEnergyQuintelReduce(rec, state, { size: 2, flags: 1 })],
    ['recordEnergyQuintelGrad', (rec, state) => recordEnergyQuintelGrad(rec, state, { size: 2, flags: 1 })],
  ]) {
    const device = createFakeDevice({ createBindGroupThrowAt: 1 });
    resetRuntimeState(device);
    const recorder = new CommandRecorder(device, `${label}_fail`);
    const state = createExternalTensor(4, 'state');
    const target = createExternalTensor(4, 'target');

    await assert.rejects(() => fn(recorder, state, target), /createBindGroup failed at 1/);
    assertPoolIsClean(`${label} bindGroup throw must release owned output`);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      false,
      `${label} must not destroy recorder-owned uniform buffer on failure`
    );
    recorder.abort();
    resetRuntimeState();
  }

  for (const [label, fn] of [
    ['recordEnergyQuintelReduce_acquire_throw', (rec, state) => recordEnergyQuintelReduce(rec, state, { size: 2, flags: 1 })],
    ['recordEnergyQuintelGrad_acquire_throw', (rec, state) => recordEnergyQuintelGrad(rec, state, { size: 2, flags: 1 })],
  ]) {
    const device = createFakeDevice({ throwOnStorageBufferAt: 1 });
    resetRuntimeState(device);
    const recorder = new CommandRecorder(device, label);
    const state = createExternalTensor(4, 'state');

    await assert.rejects(() => fn(recorder, state), /storage createBuffer failed at 1/);
    assertPoolIsClean(`${label} must leave pool clean`);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      false,
      `${label} must not destroy recorder-owned uniform buffer`
    );
    recorder.abort();
    resetRuntimeState();
  }
} finally {
  resetRuntimeState();
  if (ORIGINAL_GPU_BUFFER === undefined) {
    delete globalThis.GPUBuffer;
  } else {
    globalThis.GPUBuffer = ORIGINAL_GPU_BUFFER;
  }
}

console.log('energy-cleanup.test: ok');
