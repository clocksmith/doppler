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

const {
  applyPipelineContexts,
  restorePipelineContexts,
} = await import('../../src/inference/pipelines/context.js');
const { getRuntimeConfig, setRuntimeConfig } = await import('../../src/config/runtime.js');
const {
  getDevice,
  getKernelCapabilities,
  getPlatformConfig,
  setDevice,
} = await import('../../src/gpu/device.js');
const { EnergyPipeline } = await import('../../src/experimental/energy/pipeline.js');

{
  const original = getRuntimeConfig();
  const a = {}, b = {};
  applyPipelineContexts(a, { runtimeConfig: { inference: { sampling: { temperature: 0.25 } } } });
  applyPipelineContexts(b, { runtimeConfig: { inference: { sampling: { temperature: 0.75 } } } });
  restorePipelineContexts(a);
  assert.equal(getRuntimeConfig().inference.sampling.temperature, 0.75);
  restorePipelineContexts(b);
  assert.deepEqual(getRuntimeConfig(), original, 'out-of-order cleanup cannot resurrect a closed context');
}

class FakeBuffer {}
globalThis.GPUBuffer = FakeBuffer;

function createFakeDevice(label) {
  return {
    label,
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
      submit() {},
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
    },
    createBindGroup(descriptor) {
      return descriptor;
    },
  };
}

{
  const loss = Promise.withResolvers();
  const device = { ...createFakeDevice('lost-scope'), lost: loss.promise };
  setDevice(device);
  const target = {};
  applyPipelineContexts(target, { gpu: { device } });
  loss.resolve({ reason: 'destroyed', message: 'Test loss' });
  await loss.promise;
  assert.equal(getDevice(), null);
  restorePipelineContexts(target);
  assert.equal(getDevice(), null, 'closing a lost pipeline must not restore its destroyed device');
  assert.throws(() => setDevice(device), /lost GPU device/);
  const priorConfig = getRuntimeConfig();
  const { kernelTrace } = await import("../../src/inference/pipelines/text/observation/kernel-trace.js");
  const priorTrace = kernelTrace.captureState();
  assert.throws(() => applyPipelineContexts({}, {
    gpu: { device },
    runtimeConfig: { inference: { sampling: { temperature: 0.123 } },
      shared: { debug: { kernelTrace: { enabled: true } } } },
  }), /lost GPU device/);
  assert.equal(getRuntimeConfig(), priorConfig, 'failed scope setup restores configuration');
  assert.deepEqual(kernelTrace.captureState(), priorTrace, 'failed scope setup restores trace state');
  assert.equal(getDevice(), null);
}

{
  const loss = Promise.withResolvers();
  const device = { ...createFakeDevice('old-scope'), lost: loss.promise };
  setDevice(device);
  const target = {};
  applyPipelineContexts(target, { gpu: { device } });
  loss.resolve({ reason: 'destroyed', message: 'Test replacement' });
  await loss.promise;
  const replacement = createFakeDevice('replacement-after-loss');
  setDevice(replacement);
  restorePipelineContexts(target);
  assert.equal(getDevice(), replacement, 'closing an old scope preserves an explicitly acquired replacement');
  setDevice(null);
}

{
  const originalRuntime = getRuntimeConfig();
  const originalDevice = createFakeDevice('original');
  setDevice(originalDevice, {
    platformConfig: { platform: { id: 'original-platform', name: 'Original' } },
    adapterInfo: { vendor: 'orig', architecture: 'orig-arch', device: 'orig-device', description: '' },
  });

  const target = {
    gpuContext: { device: originalDevice },
    useGPU: false,
    memoryContext: { id: 'mem-original' },
    storageContext: { id: 'storage-original' },
    baseUrl: 'https://original.example',
    _onProgress: 'original-progress',
  };
  const overrideRuntime = {
    inference: {
      batching: {
        batchSize: 3,
      },
    },
  };
  const scopedDevice = createFakeDevice('scoped');
  const progressHandler = () => {};

  const applied = applyPipelineContexts(target, {
    runtimeConfig: overrideRuntime,
    gpu: { device: scopedDevice },
    memory: { id: 'mem-scoped' },
    storage: { id: 'storage-scoped' },
    baseUrl: 'https://scoped.example',
    onProgress: progressHandler,
  }, {
    assignGpuContext: true,
    assignUseGPU: true,
    assignMemoryContext: true,
    assignStorageContext: true,
  });

  assert.equal(applied.runtimeConfig.inference.batching.batchSize, 3);
  assert.equal(getRuntimeConfig().inference.batching.batchSize, 3);
  assert.equal(getDevice(), scopedDevice);
  assert.deepEqual(target.gpuContext, { device: scopedDevice });
  assert.equal(target.useGPU, true);
  assert.deepEqual(target.memoryContext, { id: 'mem-scoped' });
  assert.deepEqual(target.storageContext, { id: 'storage-scoped' });
  assert.equal(target.baseUrl, 'https://scoped.example');
  assert.equal(target._onProgress, progressHandler);

  const replacementRuntime = {
    inference: {
      batching: {
        batchSize: 5,
      },
    },
  };
  const replacementDevice = createFakeDevice('replacement');
  const replacement = applyPipelineContexts(target, {
    runtimeConfig: replacementRuntime,
    gpu: { device: replacementDevice },
  }, {
    assignGpuContext: true,
    assignUseGPU: true,
  });

  assert.equal(replacement.runtimeConfig.inference.batching.batchSize, 5);
  assert.equal(getRuntimeConfig().inference.batching.batchSize, 5);
  assert.equal(getDevice(), replacementDevice);

  replacement.restore();
  assert.equal(getRuntimeConfig().inference.batching.batchSize, originalRuntime.inference.batching.batchSize);
  assert.equal(getDevice(), originalDevice);
  assert.deepEqual(target.gpuContext, { device: originalDevice });
  assert.equal(target.useGPU, false);
  assert.deepEqual(target.memoryContext, { id: 'mem-original' });
  assert.deepEqual(target.storageContext, { id: 'storage-original' });
  assert.equal(target.baseUrl, 'https://original.example');
  assert.equal(target._onProgress, 'original-progress');

  assert.equal(restorePipelineContexts(target), false);
  setRuntimeConfig(originalRuntime);
  setDevice(null);
}

{
  const originalRuntime = getRuntimeConfig();
  const originalDevice = createFakeDevice('original');
  setDevice(originalDevice, {
    platformConfig: { platform: { id: 'original-platform', name: 'Original' } },
    adapterInfo: { vendor: 'orig', architecture: 'orig-arch', device: 'orig-device', description: '' },
  });

  const pipeline = new EnergyPipeline();
  const scopedDevice = createFakeDevice('energy-scoped');
  await pipeline.initialize({
    runtimeConfig: {
      inference: {
        batching: {
          batchSize: 7,
        },
      },
    },
    gpu: { device: scopedDevice },
  });

  assert.equal(getRuntimeConfig().inference.batching.batchSize, 7);
  assert.equal(getDevice(), scopedDevice);
  assert.equal(pipeline.useGPU, undefined);

  assert.equal(restorePipelineContexts(pipeline), true);
  assert.equal(getRuntimeConfig().inference.batching.batchSize, originalRuntime.inference.batching.batchSize);
  assert.equal(getDevice(), originalDevice);
  assert.equal(restorePipelineContexts(pipeline), false);
  setRuntimeConfig(originalRuntime);
  setDevice(null);
}

{
  const originalRuntime = getRuntimeConfig();
  const originalDevice = createFakeDevice('original');
  const originalPlatformConfig = {
    platform: { id: 'original-platform', name: 'Original' },
  };
  const originalAdapterInfo = {
    vendor: 'orig',
    architecture: 'orig-arch',
    device: 'orig-device',
    description: '',
  };
  setDevice(originalDevice, {
    platformConfig: originalPlatformConfig,
    adapterInfo: originalAdapterInfo,
  });

  const target = {};
  const applied = applyPipelineContexts(target, {
    gpu: { device: originalDevice },
  }, {
    assignGpuContext: true,
  });

  assert.equal(getDevice(), originalDevice);
  assert.deepEqual(getKernelCapabilities().adapterInfo, originalAdapterInfo);
  assert.deepEqual(getPlatformConfig(), originalPlatformConfig);
  assert.deepEqual(target.gpuContext, { device: originalDevice, adapterInfo: originalAdapterInfo,
    platformConfig: originalPlatformConfig, capabilities: getKernelCapabilities() });

  applied.restore();
  assert.equal(getDevice(), originalDevice);
  assert.deepEqual(getKernelCapabilities().adapterInfo, originalAdapterInfo);
  assert.deepEqual(getPlatformConfig(), originalPlatformConfig);
  setRuntimeConfig(originalRuntime);
  setDevice(null);
}

{
  const target = {};
  const storageContextAlias = { id: 'storage-alias' };
  const applied = applyPipelineContexts(target, {
    storageContext: storageContextAlias,
  }, {
    assignStorageContext: true,
  });

  assert.deepEqual(target.storageContext, storageContextAlias);
  applied.restore();
  assert.equal(target.storageContext, undefined);
}

{
  // A host binding carries the probed capability snapshot with its device.
  // Binding it must not re-derive f16 support from the advertised features.
  const device = { ...createFakeDevice('probed-binding'), features: new Set(['shader-f16']) };
  setDevice(device);
  assert.equal(getKernelCapabilities().hasF16, true, 'feature-derived capabilities report f16');
  const probed = { ...getKernelCapabilities(), hasF16: false, hasSubgroupsF16: false, submitProbeMs: 1.5 };
  const target = {};
  applyPipelineContexts(target, { gpu: { device, capabilities: probed } }, { assignGpuContext: true });
  assert.equal(target.gpuContext.device, device);
  assert.equal(getKernelCapabilities().hasF16, false, 'bound snapshot preserves the failed f16 probe');
  assert.equal(getKernelCapabilities().submitProbeMs, 1.5);
  restorePipelineContexts(target);
  assert.throws(() => applyPipelineContexts({}, { gpu: { device, capabilities: { hasF16: 'yes' } } }),
    /capability snapshot/);
  setDevice(null);
}

{
  // The device advertises shader-f16, but the compile probe failed at init.
  const device = { ...createFakeDevice('f16-probe-failed'), features: new Set(['shader-f16']) };
  setDevice(device);
  const probed = { ...getKernelCapabilities(), hasF16: false };
  setDevice(device, { capabilities: probed });
  const target = {};
  applyPipelineContexts(target, { gpu: { device } });
  assert.equal(getKernelCapabilities().hasF16, false, 'rebinding the current device keeps the failed f16 probe');
  restorePipelineContexts(target);
  assert.equal(getKernelCapabilities().hasF16, false, 'restoring the previous device keeps the failed f16 probe');
  setDevice(null);
}

console.log('pipeline-context-restoration.test: ok');
