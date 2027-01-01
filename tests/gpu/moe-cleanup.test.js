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
  runTopK,
  runMoEGather,
  runScatterAdd,
  runMoEBuildTokenOffsets,
  recordMoEBuildTokenOffsets,
  runScatterAddDynamic,
} = await import('../../src/gpu/kernels/moe.js');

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
  throwOnStorageBufferAt = null,
  throwOnUniformBufferAt = null,
  throwOnWriteBufferAt = null,
  throwOnCreateBindGroup = false,
} = {}) {
  let storageBufferCount = 0;
  let uniformBufferCount = 0;
  let writeBufferCount = 0;
  const uniformBuffers = [];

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
      submit() {},
      writeBuffer() {
        writeBufferCount += 1;
        if (writeBufferCount === throwOnWriteBufferAt) {
          throw new Error(`writeBuffer failed at ${writeBufferCount}`);
        }
      },
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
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
      return {
        clearBuffer() {},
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

function makeStorage(size, label) {
  return new FakeBuffer({ label, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
}

function makeTensor(size, shape, label) {
  return createTensor(makeStorage(size, label), 'f32', shape, label);
}

try {
  // 1. runTopK: 2nd acquireBuffer throw releases indices; uniform creation throw releases both;
  //    success destroys uniform and keeps indices & weights owned by caller.
  {
    const device = createFakeDevice({ throwOnStorageBufferAt: 2 });
    resetRuntime(device);
    await assert.rejects(
      () => runTopK(makeStorage(16, 'probs'), 1, 4, 2),
      /storage createBuffer failed at 2/
    );
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      'runTopK 2nd acquireBuffer throw must release indices'
    );
    assert.equal(device.uniformBuffers.length, 0);
    resetRuntime();
  }

  for (const [label, opts, pattern] of [
    ['uniform_create_throw', { throwOnUniformBufferAt: 1 }, /uniform createBuffer failed at 1/],
    ['uniform_write_throw', { throwOnWriteBufferAt: 1 }, /writeBuffer failed at 1/],
  ]) {
    const device = createFakeDevice(opts);
    resetRuntime(device);
    await assert.rejects(
      () => runTopK(makeStorage(16, 'probs'), 1, 4, 2),
      pattern
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `runTopK ${label} must release indices and weights`);
    for (const uniform of device.uniformBuffers) {
      assert.equal(uniform.destroyed, true, `runTopK ${label} must destroy created uniform`);
    }
    resetRuntime();
  }

  {
    const device = createFakeDevice();
    resetRuntime(device);
    const { indices, weights } = await runTopK(makeStorage(16, 'probs'), 1, 4, 2);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, true);
    assert.equal(indices.destroyed, false);
    assert.equal(weights.destroyed, false);
    assert.equal(getBufferPool().getStats().activeBuffers, 2);
    releaseBuffer(indices);
    releaseBuffer(weights);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 2. runMoEGather: 2nd and 3rd acquireBuffer throws release earlier acquired buffers;
  //    uniform creation throw releases all 3; success keeps 3 caller-owned buffers live.
  for (const throwAt of [2, 3]) {
    const device = createFakeDevice({ throwOnStorageBufferAt: throwAt });
    resetRuntime(device);
    await assert.rejects(
      () => runMoEGather(makeTensor(16, [1, 4], 'hidden'), makeStorage(8, 'expert_ids'), 1, 4, 2, 1),
      new RegExp(`storage createBuffer failed at ${throwAt}`)
    );
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      `runMoEGather acquireBuffer #${throwAt} throw must release earlier buffers`
    );
    assert.equal(device.uniformBuffers.length, 0);
    resetRuntime();
  }

  {
    const device = createFakeDevice({ throwOnUniformBufferAt: 1 });
    resetRuntime(device);
    await assert.rejects(
      () => runMoEGather(makeTensor(16, [1, 4], 'hidden'), makeStorage(8, 'expert_ids'), 1, 4, 2, 1),
      /uniform createBuffer failed at 1/
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0, 'runMoEGather uniform throw must release all 3 buffers');
    resetRuntime();
  }

  {
    const device = createFakeDevice();
    resetRuntime(device);
    const { gathered, tokenCounts, tokenMap } = await runMoEGather(
      makeTensor(16, [1, 4], 'hidden'),
      makeStorage(8, 'expert_ids'),
      1,
      4,
      2,
      1
    );
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, true);
    assert.equal(getBufferPool().getStats().activeBuffers, 3);
    releaseBuffer(gathered.buffer);
    releaseBuffer(tokenCounts);
    releaseBuffer(tokenMap);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 3. runScatterAdd: uniform throw releases owned output; caller outputBuffer untouched on failure.
  {
    const device = createFakeDevice({ throwOnUniformBufferAt: 1 });
    resetRuntime(device);
    await assert.rejects(
      () => runScatterAdd(
        makeTensor(32, [2, 1, 4], 'expert_out'),
        makeStorage(4, 'indices'),
        makeStorage(4, 'weights'),
        1,
        4,
        2,
        1
      ),
      /uniform createBuffer failed at 1/
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0, 'runScatterAdd uniform throw must release owned output');
    resetRuntime();
  }

  {
    const device = createFakeDevice({ throwOnCreateBindGroup: true });
    resetRuntime(device);
    const callerOut = makeStorage(16, 'caller_scatter_out');
    await assert.rejects(
      () => runScatterAdd(
        makeTensor(32, [2, 1, 4], 'expert_out'),
        makeStorage(4, 'indices'),
        makeStorage(4, 'weights'),
        1,
        4,
        2,
        1,
        { outputBuffer: callerOut }
      ),
      /createBindGroup failed/
    );
    assert.equal(callerOut.destroyed, false, 'runScatterAdd must not destroy caller-owned outputBuffer');
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, true);
    resetRuntime();
  }

  // 4. runMoEBuildTokenOffsets & recordMoEBuildTokenOffsets: uniform throw rollback, caller preservation,
  //    and recorder-owned uniform preservation.
  {
    const device = createFakeDevice({ throwOnUniformBufferAt: 1 });
    resetRuntime(device);
    await assert.rejects(
      () => runMoEBuildTokenOffsets(makeStorage(8, 'counts'), makeStorage(16, 'map'), 1, 2, 1, 2),
      /uniform createBuffer failed at 1/
    );
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      'runMoEBuildTokenOffsets uniform throw must release tokenOffsets'
    );
    resetRuntime();
  }

  {
    const device = createFakeDevice({ throwOnCreateBindGroup: true });
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'moe_offsets_fail');
    await assert.rejects(
      () => recordMoEBuildTokenOffsets(recorder, makeStorage(8, 'counts'), makeStorage(16, 'map'), 1, 2, 1, 2),
      /createBindGroup failed/
    );
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(
      device.uniformBuffers[0].destroyed,
      false,
      'recordMoEBuildTokenOffsets must not destroy recorder-owned uniform buffer'
    );
    recorder.abort();
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      'aborting recorder after recordMoEBuildTokenOffsets failure must release tracked tokenOffsets'
    );
    resetRuntime();
  }

  {
    const device = createFakeDevice({ throwOnUniformBufferAt: 1 });
    resetRuntime(device);
    const recorder = new CommandRecorder(device, 'moe_offsets_uniform_fail');
    const callerOut = makeStorage(8, 'caller_offsets');
    await assert.rejects(
      () => recordMoEBuildTokenOffsets(
        recorder,
        makeStorage(8, 'counts'),
        makeStorage(16, 'map'),
        1,
        2,
        1,
        2,
        { outputBuffer: callerOut }
      ),
      /uniform createBuffer failed at 1/
    );
    assert.equal(callerOut.destroyed, false, 'caller-owned tokenOffsets must stay intact on failure');
    recorder.abort();
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 5. runScatterAddDynamic: uniform throw releases owned output; caller outputBuffer untouched on failure.
  {
    const device = createFakeDevice({ throwOnUniformBufferAt: 1 });
    resetRuntime(device);
    await assert.rejects(
      () => runScatterAddDynamic(
        makeTensor(16, [1, 1, 4], 'expert_out'),
        makeStorage(4, 'indices'),
        makeStorage(4, 'weights'),
        makeStorage(4, 'offsets'),
        1,
        4,
        1,
        { weightsDtype: 'f32' }
      ),
      /uniform createBuffer failed at 1/
    );
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      'runScatterAddDynamic uniform throw must release owned output'
    );
    resetRuntime();
  }

  {
    const device = createFakeDevice({ throwOnCreateBindGroup: true });
    resetRuntime(device);
    const callerOut = makeStorage(16, 'caller_dynamic_out');
    await assert.rejects(
      () => runScatterAddDynamic(
        makeTensor(16, [1, 1, 4], 'expert_out'),
        makeStorage(4, 'indices'),
        makeStorage(4, 'weights'),
        makeStorage(4, 'offsets'),
        1,
        4,
        1,
        { weightsDtype: 'f32', outputBuffer: callerOut }
      ),
      /createBindGroup failed/
    );
    assert.equal(callerOut.destroyed, false, 'runScatterAddDynamic must not destroy caller-owned outputBuffer');
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    assert.equal(device.uniformBuffers.length, 1);
    assert.equal(device.uniformBuffers[0].destroyed, true);
    resetRuntime();
  }
} finally {
  resetRuntime();
  if (ORIGINAL_GPU_BUFFER === undefined) {
    delete globalThis.GPUBuffer;
  } else {
    globalThis.GPUBuffer = ORIGINAL_GPU_BUFFER;
  }
}

console.log('moe-cleanup.test: ok');
