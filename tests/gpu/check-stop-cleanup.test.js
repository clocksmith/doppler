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

globalThis.GPUMapMode = {
  READ: 1 << 0,
  WRITE: 1 << 1,
};

globalThis.GPUShaderStage = {
  COMPUTE: 0x2,
};

const { checkStop, recordCheckStop } = await import('../../src/gpu/kernels/check-stop.js');
const { recordCheckHotVocabStop } = await import('../../src/gpu/kernels/check-hot-vocab-stop.js');
const { CommandRecorder } = await import('../../src/gpu/command-recorder.js');
const { setDevice } = await import('../../src/gpu/device.js');
const { configurePerfGuards } = await import('../../src/debug/perf-guards.js');
const {
  acquireBuffer,
  destroyBufferPool,
  getBufferPool,
  releaseBuffer,
} = await import('../../src/memory/buffer-pool.js');
const { resetUniformCache } = await import('../../src/gpu/uniform-cache.js');

class FakeBuffer {
  constructor({ size, usage, mapReject = false, data = null }) {
    this.size = size;
    this.usage = usage;
    this.mapReject = mapReject;
    this.data = data ?? new Uint32Array(Math.max(1, size / Uint32Array.BYTES_PER_ELEMENT));
    this.destroyed = false;
    this.unmapped = false;
  }

  async mapAsync() {
    if (this.mapReject) {
      throw new Error('map failed');
    }
  }

  getMappedRange() {
    return this.data.buffer;
  }

  unmap() {
    this.unmapped = true;
  }

  destroy() {
    this.destroyed = true;
  }
}

const ORIGINAL_GPU_BUFFER = globalThis.GPUBuffer;
globalThis.GPUBuffer = FakeBuffer;

function createFakeDevice({ mapReject = false, throwOnCreateBindGroup = false } = {}) {
  const createdBuffers = [];

  const device = {
    createdBuffers,
    lost: new Promise(() => {}),
    queue: {
      submit() {},
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
      writeBuffer(buffer, offset, source) {
        const bytes = source instanceof ArrayBuffer
          ? new Uint8Array(source)
          : new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
        const target = new Uint8Array(buffer.data.buffer);
        target.set(bytes, offset);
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
    createBuffer({ size, usage }) {
      const isReadback = (usage & GPUBufferUsage.MAP_READ) !== 0;
      const buffer = new FakeBuffer({
        size,
        usage,
        mapReject: isReadback && mapReject,
      });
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
      return { ...descriptor };
    },
    createComputePipeline(descriptor) {
      return { ...descriptor };
    },
    createBindGroup(descriptor) {
      if (throwOnCreateBindGroup) {
        throw new Error('createBindGroup failed');
      }
      return { ...descriptor };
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
        copyBufferToBuffer() {},
        finish() {
          return {};
        },
      };
    },
  };

  return device;
}

configurePerfGuards({
  allowGPUReadback: true,
  trackSubmitCount: false,
  trackAllocations: false,
  logExpensiveOps: false,
  strictMode: false,
});

let activeDevice = null;
function resetRuntime(device = null) {
  if (activeDevice) {
    resetUniformCache(activeDevice);
  }
  destroyBufferPool();
  setDevice(device, { platformConfig: null });
  activeDevice = device;
  if (device) {
    getBufferPool().configure({ enablePooling: false });
  }
}

function makeStorageBuffer(size = 4, data = null) {
  return new FakeBuffer({
    size,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    data,
  });
}

try {
  {
    const device = createFakeDevice({ mapReject: true });
    resetRuntime(device);

    const sampledTokenBuffer = new FakeBuffer({
      size: 4,
      usage: GPUBufferUsage.STORAGE,
      data: new Uint32Array([7]),
    });

    await assert.rejects(
      () => checkStop({
        sampledTokenBuffer,
        eosTokenId: 7,
        maxTokens: 32,
        currentPos: 5,
      }),
      /map failed/
    );

    const [uniformBuffer, shouldStopBuffer, stagingBuffer] = device.createdBuffers;
    assert.equal(uniformBuffer.destroyed, true);
    assert.equal(shouldStopBuffer.destroyed, true);
    assert.equal(stagingBuffer.destroyed, true);
    assert.equal(stagingBuffer.unmapped, false);
    resetRuntime();
  }

  const recordVariants = [
    {
      name: 'recordCheckStop',
      invoke: (recorder, overrides = {}) => recordCheckStop(recorder, {
        sampledTokenBuffer: makeStorageBuffer(4, new Uint32Array([7])),
        eosTokenId: 7,
        maxTokens: 32,
        currentPos: 5,
        ...overrides,
      }),
      sizeError: /\[CheckStop\] shouldStopBuffer too small/,
    },
    {
      name: 'recordCheckHotVocabStop',
      invoke: (recorder, overrides = {}) => recordCheckHotVocabStop(recorder, {
        sampledTokenBuffer: makeStorageBuffer(4, new Uint32Array([7])),
        hotTokenIndexMapBuffer: makeStorageBuffer(16),
        nextInputTokenBuffer: makeStorageBuffer(4),
        hotTokenSentinel: 0xffffffff,
        eosTokenId: 7,
        maxTokens: 32,
        currentPos: 5,
        ...overrides,
      }),
      sizeError: /\[CheckHotVocabStop\] shouldStopBuffer too small/,
    },
  ];

  for (const variant of recordVariants) {
    // 1. Success path with kernel-acquired buffer transfers ownership to caller.
    {
      const device = createFakeDevice();
      resetRuntime(device);
      const recorder = new CommandRecorder(device, `${variant.name}_ok`);
      const out = await variant.invoke(recorder);
      assert.equal(out.destroyed, false, `${variant.name}: returned buffer stays live`);
      assert.equal(getBufferPool().getStats().activeBuffers, 1, `${variant.name}: caller owns acquired output`);
      await recorder.submitAndWait();
      releaseBuffer(out);
      assert.equal(getBufferPool().getStats().activeBuffers, 0, `${variant.name}: pool clean after caller release`);
      resetRuntime();
    }

    // 2. Kernel-acquired buffer is released on createBindGroup throw (zero pool leak).
    {
      const device = createFakeDevice({ throwOnCreateBindGroup: true });
      resetRuntime(device);
      const recorder = new CommandRecorder(device, `${variant.name}_bg_throw`);
      await assert.rejects(
        () => variant.invoke(recorder),
        /createBindGroup failed/
      );
      assert.equal(
        getBufferPool().getStats().activeBuffers,
        0,
        `${variant.name}: kernel-owned shouldStopBuffer must be released on createBindGroup throw`
      );
      await recorder.abort();
      assert.equal(getBufferPool().getStats().activeBuffers, 0);
      resetRuntime();
    }

    // 3. Kernel-acquired buffer is released on recordDispatch throw (zero pool leak).
    {
      const device = createFakeDevice();
      resetRuntime(device);
      const recorder = new CommandRecorder(device, `${variant.name}_dispatch_throw`);
      recorder.recordDispatch = () => {
        throw new Error('recordDispatch failed');
      };
      await assert.rejects(
        () => variant.invoke(recorder),
        /recordDispatch failed/
      );
      assert.equal(
        getBufferPool().getStats().activeBuffers,
        0,
        `${variant.name}: kernel-owned shouldStopBuffer must be released on recordDispatch throw`
      );
      await recorder.abort();
      assert.equal(getBufferPool().getStats().activeBuffers, 0);
      resetRuntime();
    }

    // 4. Caller-provided shouldStopBuffer is never released/destroyed on createBindGroup throw.
    {
      const device = createFakeDevice({ throwOnCreateBindGroup: true });
      resetRuntime(device);
      const recorder = new CommandRecorder(device, `${variant.name}_caller_bg_throw`);
      const callerPoolBuf = acquireBuffer(8, undefined, `${variant.name}_caller_pool`);
      assert.equal(getBufferPool().getStats().activeBuffers, 1);
      await assert.rejects(
        () => variant.invoke(recorder, { shouldStopBuffer: callerPoolBuf }),
        /createBindGroup failed/
      );
      assert.equal(callerPoolBuf.destroyed, false, `${variant.name}: caller-owned buffer must stay intact`);
      assert.equal(
        getBufferPool().getStats().activeBuffers,
        1,
        `${variant.name}: caller-owned pooled buffer must not be released by kernel`
      );
      await recorder.abort();
      releaseBuffer(callerPoolBuf);
      assert.equal(getBufferPool().getStats().activeBuffers, 0);
      resetRuntime();
    }

    // 5. Caller-provided shouldStopBuffer is never released/destroyed on recordDispatch throw.
    {
      const device = createFakeDevice();
      resetRuntime(device);
      const recorder = new CommandRecorder(device, `${variant.name}_caller_dispatch_throw`);
      recorder.recordDispatch = () => {
        throw new Error('recordDispatch failed');
      };
      const callerBuf = makeStorageBuffer(8);
      await assert.rejects(
        () => variant.invoke(recorder, { shouldStopBuffer: callerBuf }),
        /recordDispatch failed/
      );
      assert.equal(callerBuf.destroyed, false, `${variant.name}: caller buffer untouched on recordDispatch throw`);
      assert.equal(getBufferPool().getStats().activeBuffers, 0);
      await recorder.abort();
      resetRuntime();
    }

    // 6. Caller-provided shouldStopBuffer too small: throws fail-closed and never releases caller buffer.
    {
      const device = createFakeDevice();
      resetRuntime(device);
      const recorder = new CommandRecorder(device, `${variant.name}_too_small`);
      const smallCallerBuf = acquireBuffer(4, undefined, `${variant.name}_caller_small`);
      assert.equal(getBufferPool().getStats().activeBuffers, 1);
      const tooLargeTokenIndex = Math.floor(smallCallerBuf.size / Uint32Array.BYTES_PER_ELEMENT);
      await assert.rejects(
        () => variant.invoke(recorder, { tokenIndex: tooLargeTokenIndex, shouldStopBuffer: smallCallerBuf }),
        variant.sizeError
      );
      assert.equal(smallCallerBuf.destroyed, false, `${variant.name}: undersized caller buffer must stay intact`);
      assert.equal(
        getBufferPool().getStats().activeBuffers,
        1,
        `${variant.name}: undersized caller buffer must not be released by kernel`
      );
      await recorder.abort();
      releaseBuffer(smallCallerBuf);
      assert.equal(getBufferPool().getStats().activeBuffers, 0);
      resetRuntime();
    }
  }
} finally {
  resetRuntime();
  if (ORIGINAL_GPU_BUFFER === undefined) {
    delete globalThis.GPUBuffer;
  } else {
    globalThis.GPUBuffer = ORIGINAL_GPU_BUFFER;
  }
}
console.log('check-stop-cleanup.test: ok');
