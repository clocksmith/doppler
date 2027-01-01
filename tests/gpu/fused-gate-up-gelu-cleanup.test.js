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
const { createWeightBuffer } = await import('../../src/gpu/weight-buffer.js');
const {
  acquireBuffer,
  destroyBufferPool,
  getBufferPool,
  releaseBuffer,
} = await import('../../src/memory/buffer-pool.js');
const {
  getUniformCache,
  releaseUniformBuffer,
  resetUniformCache,
} = await import('../../src/gpu/uniform-cache.js');
const { clearPipelineCaches } = await import('../../src/gpu/kernels/pipeline-cache.js');
const { clearShaderCaches } = await import('../../src/gpu/kernels/shader-cache.js');
const { getRuntimeConfig, setRuntimeConfig } = await import('../../src/config/runtime.js');
const {
  runFusedGateUpGelu,
  recordFusedGateUpGelu,
} = await import('../../src/gpu/kernels/fused-gate-up-gelu.js');

class FakeBuffer {
  constructor({ label = '', size, usage }) {
    this.label = label;
    this.size = size;
    this.usage = usage;
    this.destroyed = false;
    this.bytes = new Uint8Array(Math.max(4, size));
  }

  destroy() {
    this.destroyed = true;
  }
}

const ORIGINAL_GPU_BUFFER = globalThis.GPUBuffer;
const ORIGINAL_RUNTIME = structuredClone(getRuntimeConfig());
globalThis.GPUBuffer = FakeBuffer;

function createFakeDevice({
  throwOnCreateBindGroup = false,
  throwOnCreateCommandEncoder = false,
} = {}) {
  const createdBuffers = [];
  const pipelineDescriptors = [];
  const bindGroupDescriptors = [];
  const dispatches = [];
  let createCommandEncoderCalls = 0;

  return {
    createdBuffers,
    pipelineDescriptors,
    bindGroupDescriptors,
    dispatches,
    get createCommandEncoderCalls() {
      return createCommandEncoderCalls;
    },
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
      submit(commands) {
        for (const cmd of commands ?? []) {
          for (const group of cmd?.groups ?? []) {
            for (const entry of group?.entries ?? []) {
              assert.equal(
                entry.resource.buffer.destroyed,
                false,
                `recorded binding "${entry.resource.buffer.label}" must remain alive until submit`
              );
            }
          }
        }
      },
      writeBuffer(buffer, offset, data) {
        const bytes = data instanceof ArrayBuffer
          ? new Uint8Array(data)
          : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        buffer.bytes.set(bytes, offset);
      },
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
    },
    createBuffer({ label = '', size, usage }) {
      const buffer = new FakeBuffer({ label, size, usage });
      createdBuffers.push(buffer);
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
      pipelineDescriptors.push(descriptor);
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
      bindGroupDescriptors.push(descriptor);
      return descriptor;
    },
    createCommandEncoder() {
      createCommandEncoderCalls += 1;
      if (throwOnCreateCommandEncoder) {
        throw new Error('createCommandEncoder failed');
      }
      const groups = [];
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup(_index, group) {
              groups.push(group);
            },
            dispatchWorkgroups(x, y, z) {
              dispatches.push({ x, y, z });
            },
            end() {},
          };
        },
        finish() {
          return { groups };
        },
      };
    },
    destroy() {},
  };
}

let activeDevice = null;
function resetRuntime(device = null) {
  if (activeDevice) {
    resetUniformCache(activeDevice);
  }
  destroyBufferPool();
  clearPipelineCaches();
  clearShaderCaches();
  setDevice(device, device ? {
    platformConfig: null,
    capabilities: { hasF16: true, hasSubgroups: true },
  } : { platformConfig: null });
  activeDevice = device;
  if (device) {
    getBufferPool().configure({ enablePooling: false });
  }
}

function makeInputs(M = 2, hiddenSize = 64, intermediateSize = 128) {
  const inputBuf = new FakeBuffer({
    label: 'input_f16',
    size: M * hiddenSize * 2,
    usage: GPUBufferUsage.STORAGE,
  });
  const input = createTensor(inputBuf, 'f16', [M, hiddenSize], 'input_f16');
  const wGate = createWeightBuffer(
    new FakeBuffer({ label: 'w_gate', size: hiddenSize * intermediateSize * 2, usage: GPUBufferUsage.STORAGE }),
    'f16',
    'row',
    [intermediateSize, hiddenSize],
    'w_gate'
  );
  const wUp = createWeightBuffer(
    new FakeBuffer({ label: 'w_up', size: hiddenSize * intermediateSize * 2, usage: GPUBufferUsage.STORAGE }),
    'f16',
    'row',
    [intermediateSize, hiddenSize],
    'w_up'
  );
  return { input, wGate, wUp };
}

try {
  // 1. Immediate runFusedGateUpGelu resolves fused_ffn/gate_up_gelu_gated_tiled_f16,
  //    dispatches expected geometry, and destroys its uncached uniform on success.
  {
    const device = createFakeDevice();
    resetRuntime(device);
    const { input, wGate, wUp } = makeInputs(3, 64, 192);
    const out = await runFusedGateUpGelu(input, wGate, wUp, {
      M: 3,
      hiddenSize: 64,
      intermediateSize: 192,
      transposeB: true,
    });
    assert.equal(out.dtype, 'f16');
    assert.deepEqual(out.shape, [3, 192]);
    assert.equal(device.pipelineDescriptors.length, 1);
    assert.equal(device.pipelineDescriptors[0].compute.entryPoint, 'main');
    assert.deepEqual(device.pipelineDescriptors[0].compute.constants, {
      WORKGROUP_SIZE: 256,
      COLS_PER_WG: 64,
    });
    assert.deepEqual(device.dispatches, [{ x: 3, y: 3, z: 1 }]);
    const immediateUniform = device.createdBuffers.find((b) => b.label === 'fused_gate_up_gelu_uniforms');
    assert.ok(immediateUniform, 'expected immediate uncached uniform buffer');
    assert.equal(immediateUniform.destroyed, true, 'immediate uniform buffer must be destroyed on success');
    const view = new DataView(immediateUniform.bytes.buffer);
    assert.equal(view.getUint32(0, true), 3);
    assert.equal(view.getUint32(4, true), 64);
    assert.equal(view.getUint32(8, true), 192);
    assert.equal(view.getUint32(12, true), 1);
    releaseBuffer(out.buffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 2. Recorded recordFusedGateUpGelu must NOT prematurely release its UniformBufferCache entry
  //    under cache eviction pressure before recorder.submit().
  {
    setRuntimeConfig({
      shared: {
        gpuCache: {
          uniformCacheMaxEntries: 2,
        },
      },
    });
    try {
      const device = createFakeDevice();
      resetRuntime(device);
      const recorder = new CommandRecorder(device, 'fused_gate_up_gelu_record_uniform_lifetime');
      const { input, wGate, wUp } = makeInputs(2, 64, 128);
      const out = await recordFusedGateUpGelu(recorder, input, wGate, wUp, {
        M: 2,
        hiddenSize: 64,
        intermediateSize: 128,
        transposeB: true,
      });
      const recordedUniform = device.bindGroupDescriptors[0].entries[0].resource.buffer;
      const cache = getUniformCache(device);
      assert.equal(cache.isCached(recordedUniform), true, 'recorded uniform must live in UniformBufferCache');

      // Allocate a newer entry and release it (refCount=0), then trigger capacity eviction.
      // Because recordedUniform still has refCount >= 1, LRU eviction must evict the released
      // entry instead of recordedUniform.
      const fillerA = cache.getOrCreate(new Uint32Array([11, 22, 33, 44]).buffer, 'filler_a');
      releaseUniformBuffer(fillerA);
      const fillerB = cache.getOrCreate(new Uint32Array([55, 66, 77, 88]).buffer, 'filler_b');
      cache.flushPendingDestruction();

      assert.equal(
        cache.isCached(recordedUniform),
        true,
        'recorded uniform must stay pinned in UniformBufferCache before recorder.submit()'
      );
      assert.equal(
        recordedUniform.destroyed,
        false,
        'recorded uniform must not be evicted/destroyed before recorder.submit()'
      );
      assert.equal(fillerA.destroyed, true, 'released idle filler should be evicted first');

      await recorder.submitAndWait();
      releaseUniformBuffer(fillerB);
      releaseBuffer(out.buffer);
      assert.equal(getBufferPool().getStats().activeBuffers, 0);
      resetRuntime();
    } finally {
      setRuntimeConfig(ORIGINAL_RUNTIME);
    }
  }

  // 3. Immediate failure cleanup: createBindGroup throw, dispatch throw, and getBuffer throw
  //    must release kernel-owned output and destroy uncached uniform; caller-owned outputBuffer
  //    must remain untouched.
  for (const scenario of ['bindgroup', 'dispatch', 'getBuffer']) {
    const device = createFakeDevice({
      throwOnCreateBindGroup: scenario === 'bindgroup',
      throwOnCreateCommandEncoder: scenario === 'dispatch',
    });
    resetRuntime(device);
    const { input, wGate, wUp } = makeInputs(2, 64, 128);
    const badGate = scenario === 'getBuffer' ? null : wGate;
    const expectedErr = scenario === 'bindgroup'
      ? /createBindGroup failed/
      : (scenario === 'dispatch' ? /createCommandEncoder failed/ : /Expected GPUBuffer or WeightBuffer|buffer/i);

    // 3a. Kernel-owned output
    await assert.rejects(
      () => runFusedGateUpGelu(input, badGate, wUp, {
        M: 2,
        hiddenSize: 64,
        intermediateSize: 128,
      }),
      expectedErr
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `${scenario}: kernel-owned output leaked`);
    const uniformsA = device.createdBuffers.filter((b) => b.label === 'fused_gate_up_gelu_uniforms');
    assert.equal(uniformsA.length, 1);
    assert.equal(uniformsA[0].destroyed, true, `${scenario}: immediate uniform leaked`);

    // 3b. Caller-owned outputBuffer preserved untouched
    const callerOut = acquireBuffer(2 * 128 * 2, undefined, 'caller_fused_out');
    assert.equal(getBufferPool().getStats().activeBuffers, 1);
    await assert.rejects(
      () => runFusedGateUpGelu(input, badGate, wUp, {
        M: 2,
        hiddenSize: 64,
        intermediateSize: 128,
        outputBuffer: callerOut,
      }),
      expectedErr
    );
    assert.equal(callerOut.destroyed, false, `${scenario}: caller outputBuffer must remain intact`);
    assert.equal(getBufferPool().getStats().activeBuffers, 1, `${scenario}: caller outputBuffer must not be released`);
    const uniformsB = device.createdBuffers.filter((b) => b.label === 'fused_gate_up_gelu_uniforms');
    assert.equal(uniformsB.length, 2);
    assert.equal(uniformsB[1].destroyed, true, `${scenario}: immediate uniform leaked with caller output`);
    releaseBuffer(callerOut);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 4. Recorded failure cleanup: createBindGroup and recordDispatch throws release kernel-owned
  //    output and preserve caller-owned outputBuffer untouched.
  for (const scenario of ['bindgroup', 'recordDispatch']) {
    const device = createFakeDevice({
      throwOnCreateBindGroup: scenario === 'bindgroup',
    });
    resetRuntime(device);
    const recorder = new CommandRecorder(device, `fused_record_fail_${scenario}`);
    if (scenario === 'recordDispatch') {
      recorder.recordDispatch = () => {
        throw new Error('recordDispatch failed');
      };
    }
    const { input, wGate, wUp } = makeInputs(2, 64, 128);
    const expectedErr = scenario === 'bindgroup' ? /createBindGroup failed/ : /recordDispatch failed/;

    await assert.rejects(
      () => recordFusedGateUpGelu(recorder, input, wGate, wUp, {
        M: 2,
        hiddenSize: 64,
        intermediateSize: 128,
      }),
      expectedErr
    );
    assert.equal(getBufferPool().getStats().activeBuffers, 0, `recorded ${scenario}: kernel-owned output leaked`);

    const callerOut = acquireBuffer(2 * 128 * 2, undefined, 'caller_recorded_fused_out');
    await assert.rejects(
      () => recordFusedGateUpGelu(recorder, input, wGate, wUp, {
        M: 2,
        hiddenSize: 64,
        intermediateSize: 128,
        outputBuffer: callerOut,
      }),
      expectedErr
    );
    assert.equal(callerOut.destroyed, false, `recorded ${scenario}: caller outputBuffer must remain intact`);
    assert.equal(getBufferPool().getStats().activeBuffers, 1);
    await recorder.abort();
    releaseBuffer(callerOut);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 5. Cross-device cache re-keying: setDevice(device2) must dispatch on device2, never device1.
  {
    const device1 = createFakeDevice();
    resetRuntime(device1);
    const inputs1 = makeInputs(2, 64, 128);
    const out1 = await runFusedGateUpGelu(inputs1.input, inputs1.wGate, inputs1.wUp, {
      M: 2,
      hiddenSize: 64,
      intermediateSize: 128,
    });
    assert.equal(device1.createCommandEncoderCalls, 1);
    releaseBuffer(out1.buffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);

    const device2 = createFakeDevice();
    resetRuntime(device2);
    const inputs2 = makeInputs(2, 64, 128);
    const out2 = await runFusedGateUpGelu(inputs2.input, inputs2.wGate, inputs2.wUp, {
      M: 2,
      hiddenSize: 64,
      intermediateSize: 128,
    });
    assert.equal(device2.createCommandEncoderCalls, 1, 'second device must execute the dispatch');
    assert.equal(device1.createCommandEncoderCalls, 1, 'stale first device must not be dispatched again');
    releaseBuffer(out2.buffer);
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }

  // 6. Input validation fails before buffer allocation.
  {
    const device = createFakeDevice();
    resetRuntime(device);
    const { input, wGate, wUp } = makeInputs(2, 64, 128);
    await assert.rejects(
      () => runFusedGateUpGelu(input, wGate, wUp, { M: 0, hiddenSize: 64, intermediateSize: 128 }),
      /must be positive/
    );
    await assert.rejects(
      () => runFusedGateUpGelu(input, wGate, wUp, { M: Number.NaN, hiddenSize: 64, intermediateSize: 128 }),
      /must be finite/
    );
    const f32Input = createTensor(
      new FakeBuffer({ size: 2 * 64 * 4, usage: GPUBufferUsage.STORAGE }),
      'f32',
      [2, 64],
      'input_f32'
    );
    await assert.rejects(
      () => runFusedGateUpGelu(f32Input, wGate, wUp, { M: 2, hiddenSize: 64, intermediateSize: 128 }),
      /input must be f16/
    );
    assert.equal(device.createdBuffers.length, 0, 'invalid inputs must fail before allocating buffers');
    assert.equal(getBufferPool().getStats().activeBuffers, 0);
    resetRuntime();
  }
} finally {
  setRuntimeConfig(ORIGINAL_RUNTIME);
  resetRuntime();
  if (ORIGINAL_GPU_BUFFER === undefined) {
    delete globalThis.GPUBuffer;
  } else {
    globalThis.GPUBuffer = ORIGINAL_GPU_BUFFER;
  }
}

console.log('fused-gate-up-gelu-cleanup.test: ok');
