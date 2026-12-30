import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';

globalThis.GPUBufferUsage = globalThis.GPUBufferUsage ?? {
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

globalThis.GPUMapMode = globalThis.GPUMapMode ?? {
  READ: 1 << 0,
  WRITE: 1 << 1,
};

const { setDevice } = await import('../../src/gpu/device.js');
const { configurePerfGuards } = await import('../../src/debug/perf-guards.js');
const {
  acquireBuffer,
  destroyBufferPool,
  getBufferPool,
  isBufferActive,
  releaseBuffer,
} = await import('../../src/memory/buffer-pool.js');
const { CommandRecorder } = await import('../../src/gpu/command-recorder.js');

const execTarget = new URL('../../src/inference/pipelines/text/partitions/partition-execution.js', import.meta.url).href;
const wireTarget = new URL('../../src/inference/pipelines/text/partitions/partition-wire.js', import.meta.url).href;

let harness = null;

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

async function flushEventLoop(turns = 2) {
  for (let i = 0; i < turns; i++) {
    await new Promise((resolve) => setImmediate(resolve));
  }
}

class FakeBuffer {
  constructor({ size, usage, label = '' }, device) {
    this.size = size;
    this.usage = usage;
    this.label = label;
    this.bytes = new Uint8Array(size);
    this.__dopplerFakeGPUBuffer = true;
    this.mapped = false;
    this.destroyed = false;
    this._device = device;
  }

  async mapAsync(mode, offset = 0, size = this.size - offset) {
    assert.equal(this.destroyed, false, 'cannot mapAsync destroyed buffer');
    assert.equal(this.mapped, false, 'cannot mapAsync already mapped buffer');
    assert.equal(mode, GPUMapMode.READ, 'staging mapAsync uses READ mode');
    this._device.mapAsyncCalls.push({ buffer: this, mode, offset, size });
    if (this._device.onMapAsync) {
      await this._device.onMapAsync(this, { mode, offset, size });
    }
    this.mapped = true;
  }

  getMappedRange(offset = 0, size = this.size - offset) {
    assert.equal(this.mapped, true, 'getMappedRange requires mapped buffer');
    assert.ok(offset >= 0 && offset + size <= this.size, 'getMappedRange within bounds');
    return this.bytes.buffer.slice(offset, offset + size);
  }

  unmap() {
    assert.equal(this.mapped, true, 'unmap requires mapped buffer');
    this.mapped = false;
    this._device.unmapCalls += 1;
  }

  destroy() {
    if (!this.destroyed) {
      this.destroyed = true;
      this._device.destroyedBuffers.push(this);
    }
  }
}

function createFakeDevice(options = {}) {
  const device = {
    createdBuffers: [],
    destroyedBuffers: [],
    copies: [],
    mapAsyncCalls: [],
    unmapCalls: 0,
    submitCalls: 0,
    onSubmittedWorkDoneCalls: 0,
    submitThrows: options.submitThrows ?? null,
    onMapAsync: options.onMapAsync ?? null,
    onSubmittedWorkDoneHook: options.onSubmittedWorkDoneHook ?? null,
    features: new Set(options.features ?? ['shader-f16']),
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
      maxQuerySetSize: 64,
    },
    queue: {
      submit(commandBuffers) {
        device.submitCalls += 1;
        if (device.submitThrows) {
          throw device.submitThrows;
        }
        for (const cmd of commandBuffers) {
          for (const op of cmd.ops) {
            if (op.type === 'copy') {
              assert.equal(op.size % 4, 0, 'WebGPU copyBufferToBuffer size must be 4-byte aligned');
              assert.equal(op.srcOffset % 4, 0, 'WebGPU copyBufferToBuffer srcOffset must be 4-byte aligned');
              assert.equal(op.dstOffset % 4, 0, 'WebGPU copyBufferToBuffer dstOffset must be 4-byte aligned');
              assert.ok(op.srcOffset + op.size <= op.src.size, 'copy src within bounds');
              assert.ok(op.dstOffset + op.size <= op.dst.size, 'copy dst within bounds');
              op.dst.bytes.set(
                op.src.bytes.subarray(op.srcOffset, op.srcOffset + op.size),
                op.dstOffset
              );
            }
          }
        }
      },
      writeBuffer(buffer, offset, data, dataOffset = 0, size) {
        const src = ArrayBuffer.isView(data)
          ? new Uint8Array(data.buffer, data.byteOffset + dataOffset, size ?? (data.byteLength - dataOffset))
          : new Uint8Array(data, dataOffset, size ?? (data.byteLength - dataOffset));
        buffer.bytes.set(src, offset);
      },
      onSubmittedWorkDone() {
        device.onSubmittedWorkDoneCalls += 1;
        if (device.onSubmittedWorkDoneHook) {
          return device.onSubmittedWorkDoneHook();
        }
        return Promise.resolve();
      },
    },
    createBindGroup(descriptor = {}) {
      return { descriptor };
    },
    createBuffer({ size, usage, label = '' }) {
      const buffer = new FakeBuffer({ size, usage, label }, device);
      device.createdBuffers.push(buffer);
      return buffer;
    },
    createCommandEncoder() {
      const ops = [];
      return {
        copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
          device.copies.push({ src, srcOffset, dst, dstOffset, size });
          ops.push({ type: 'copy', src, srcOffset, dst, dstOffset, size });
        },
        finish() {
          return { ops };
        },
      };
    },
  };
  return device;
}

globalThis.__partitionCoalesceHarness = {
  async processLayer(layer, previous, numTokens, prefill, context) {
    if (harness.onProcessLayer) {
      await harness.onProcessLayer({ layer, previous, numTokens, prefill, context });
    }
    const out = acquireBuffer(previous.size, undefined, 'test_layer_output');
    out.bytes.set(previous.bytes);
    if (harness.layerOutputBytes) {
      out.bytes.set(harness.layerOutputBytes, 0);
    }
    return out;
  },
  async recordCastF16ToF32(_recorder, tensor) {
    const count = tensor.shape.reduce((a, b) => a * b, 1);
    const out = acquireBuffer(count * 4, undefined, 'test_cast_f16_to_f32');
    const srcView = new DataView(tensor.buffer.bytes.buffer, tensor.buffer.bytes.byteOffset, count * 2);
    const dstView = new DataView(out.bytes.buffer, out.bytes.byteOffset, count * 4);
    for (let i = 0; i < count; i++) {
      // Preserve uint16 bit pattern in float32 payload so f32->f16 round-trip verifies exact bytes.
      dstView.setUint32(i * 4, srcView.getUint16(i * 2, true), true);
    }
    return { buffer: out, dtype: 'f32', shape: tensor.shape };
  },
  async castF16ToF32(tensor) {
    return globalThis.__partitionCoalesceHarness.recordCastF16ToF32(null, tensor);
  },
  async recordCastF32ToF16(_recorder, tensor, options = {}) {
    const count = tensor.shape.reduce((a, b) => a * b, 1);
    const out = options.outputBuffer ?? acquireBuffer(count * 2, undefined, 'test_cast_f32_to_f16');
    const srcView = new DataView(tensor.buffer.bytes.buffer, tensor.buffer.bytes.byteOffset, count * 4);
    const dstView = new DataView(out.bytes.buffer, out.bytes.byteOffset, count * 2);
    for (let i = 0; i < count; i++) {
      dstView.setUint16(i * 2, srcView.getUint32(i * 4, true) & 0xffff, true);
    }
    return { buffer: out, dtype: 'f16', shape: tensor.shape };
  },
  async recordCheckFinitenessF32(_recorder, _input, _size, status) {
    const guardWord = harness?.finitenessGuardWord ?? 0;
    new DataView(status.bytes.buffer, status.bytes.byteOffset, 16).setUint32(0, guardWord, true);
  },
  async recordLogitsGPU(_recorder, _hidden, _numTokens, _weights, _config) {
    const vocabSize = harness.vocabSize ?? 16;
    const buf = acquireBuffer(vocabSize * 4, undefined, 'test_recorded_logits');
    return { logitsBuffer: buf, vocabSize, logitsDtype: 'f32' };
  },
  async recordArgmax(_recorder, _logitsBuffer, _vocabSize, _options) {
    const out = acquireBuffer(4, undefined, 'test_argmax_out');
    new DataView(out.bytes.buffer, out.bytes.byteOffset, 4).setUint32(0, harness.argmaxTokenId ?? 11, true);
    return out;
  },
  async computeLogits() {
    const vocabSize = harness.vocabSize ?? 16;
    return { logitsBuffer: acquireBuffer(vocabSize * 4, undefined, 'test_compute_logits'), vocabSize };
  },
  getLogitsWeights() {
    return harness.logitsWeights;
  },
  getLogitsConfig(_state, phase) {
    return { ...harness.logitsConfig, executionPhase: phase };
  },
  resolveLayerPartition(manifest, modelPartition) {
    return modelPartition.resolvedPartition;
  },
};

const execStubs = {
  '../execution/layer.js': 'export const processLayer = (...a) => globalThis.__partitionCoalesceHarness.processLayer(...a);',
  '../../../../gpu/kernels/cast.js': `export const recordCastF16ToF32 = (...a) => globalThis.__partitionCoalesceHarness.recordCastF16ToF32(...a);
    export const castF16ToF32 = (...a) => globalThis.__partitionCoalesceHarness.castF16ToF32(...a);
    export const recordCastF32ToF16 = (...a) => globalThis.__partitionCoalesceHarness.recordCastF32ToF16(...a);`,
  '../generator/session/session-context.js': 'export const buildLayerContext = (state, recorder) => ({ state, recorder, currentSeqLen: state.currentSeqLen, sharedAttentionState: null });',
  '../logits/gpu.js': 'export const recordLogitsGPU = (...a) => globalThis.__partitionCoalesceHarness.recordLogitsGPU(...a);',
  '../logits/index.js': 'export const computeLogits = (...a) => globalThis.__partitionCoalesceHarness.computeLogits(...a);',
  '../logits/logits-config.js': `export const getLogitsWeights = (...a) => globalThis.__partitionCoalesceHarness.getLogitsWeights(...a);
    export const getLogitsConfig = (...a) => globalThis.__partitionCoalesceHarness.getLogitsConfig(...a);`,
  '../../../../gpu/kernels/sample.js': 'export const recordArgmax = (...a) => globalThis.__partitionCoalesceHarness.recordArgmax(...a);',
  '../execution/layer-partition-contract.js': `export { validateActivationTensorShape, getPartitionActivationContract } from '${new URL('../../src/inference/pipelines/text/execution/layer-partition-contract.js', import.meta.url).href}';
    export const resolveLayerPartition = (...a) => globalThis.__partitionCoalesceHarness.resolveLayerPartition(...a);`,
};

const wireStubs = {
  '../../../../gpu/kernels/cast.js': 'export const recordCastF32ToF16 = (...a) => globalThis.__partitionCoalesceHarness.recordCastF32ToF16(...a);',
  '../../../../gpu/kernels/check-finiteness-f32.js': 'export const recordCheckFinitenessF32 = (...a) => globalThis.__partitionCoalesceHarness.recordCheckFinitenessF32(...a);',
};

registerHooks({
  resolve(specifier, context, next) {
    if (context.parentURL === execTarget && execStubs[specifier]) {
      return { url: `data:text/javascript,${encodeURIComponent(execStubs[specifier])}`, shortCircuit: true };
    }
    if (context.parentURL === wireTarget && wireStubs[specifier]) {
      return { url: `data:text/javascript,${encodeURIComponent(wireStubs[specifier])}`, shortCircuit: true };
    }
    return next(specifier, context);
  },
});

const { executePartitionLayers } = await import('../../src/inference/pipelines/text/partitions/partition-execution.js');
const { readPartitionF16Boundary } = await import('../../src/inference/pipelines/text/partitions/partition-wire.js');

function createState(options = {}) {
  const hiddenSize = options.hiddenSize ?? 4;
  const hasLmHead = options.hasLmHead === true;
  const wireCast = options.wireCast === true;
  const activationDtype = options.activationDtype ?? (wireCast ? 'f16' : 'f32');
  const activationPrecision = options.activationPrecision ?? (wireCast ? 'f16' : activationDtype);
  const intermediatePrecision = activationPrecision === 'two-f32' ? 'two-f32' : 'f32';
  const activationComponents = activationPrecision === 'two-f32' ? 2 : 1;
  const activationElementStrideBytes = activationPrecision === 'two-f32' ? 8 : (activationDtype === 'f16' ? 2 : 4);
  const executionDtype = wireCast ? 'f32' : activationDtype;
  const profilerEnabled = options.profilerEnabled === true;
  const defaultDisableCommandBatching = options.defaultDisableCommandBatching === true;

  const plan = {
    activationDtype,
    activationPrecision,
    activationComponents,
    activationElementStrideBytes,
    ...(wireCast ? { executionPrecision: 'f32' } : {}),
    partitions: [{ inputContract: { type: 'activation' } }],
  };

  return {
    useGPU: true,
    currentSeqLen: options.currentSeqLen ?? 2,
    manifest: { modelId: 'test-model' },
    modelConfig: {
      hiddenSize,
      intermediateSize: hiddenSize * 2,
      vocabSize: options.vocabSize ?? 16,
      numKvSharedLayers: 0,
      hiddenSizePerLayerInput: null,
      decodeStrategy: 'incremental',
      causalAttention: true,
      layerTypes: ['full_attention', 'full_attention'],
      normalizationType: 'rmsnorm',
    },
    kvCache: { maxSeqLen: 64 },
    modelPartition: {
      index: hasLmHead ? 1 : 0,
      plan,
      resolvedPartition: { layerRange: [0, 1], hasEmbedding: false, hasLmHead },
    },
    resolvedRuntimeSession: {
      runtime: {
        session: {
          intermediatePrecision,
          usePreparedDecodeWorkspace: false,
        },
      },
    },
    runtimeConfig: {
      shared: {
        kernelWarmup: { warmGeneration: null },
        debug: {
          profiler: { enabled: profilerEnabled },
          probes: null,
        },
      },
      inference: {
        session: {
          usePostFfnNextInputRMSNormPairFusion: false,
          prefillChunkLayers: 8,
          prefillTokenChunkSize: null,
          usePreparedDecodeWorkspace: false,
        },
      },
    },
    executionPlanState: {
      activePlanId: 'primary',
      primaryPlan: {
        id: 'primary',
        activationDtype: executionDtype,
        activationPrecision: intermediatePrecision === 'two-f32' ? 'two-f32' : executionDtype,
        activationComponents,
        activationElementStrideBytes: intermediatePrecision === 'two-f32' ? 8 : (executionDtype === 'f16' ? 2 : 4),
        finitenessGuardEnabled: false,
        defaultDisableCommandBatching,
      },
    },
    weights: new Map(),
  };
}

function makeBytes(length, fillFn) {
  const bytes = new Uint8Array(length);
  for (let i = 0; i < length; i++) bytes[i] = fillFn(i);
  return bytes;
}

function withDevice(deviceOptions, fn) {
  return (async () => {
    const device = createFakeDevice(deviceOptions);
    setDevice(device);
    harness = {
      finitenessGuardWord: 0,
      argmaxTokenId: 11,
      vocabSize: 16,
      logitsWeights: {
        finalNorm: new FakeBuffer({ size: 64, usage: GPUBufferUsage.STORAGE }, device),
        lmHead: new FakeBuffer({ size: 256, usage: GPUBufferUsage.STORAGE }, device),
      },
      logitsConfig: {
        hiddenSize: 4,
        vocabSize: 16,
        normalizationType: 'rmsnorm',
        largeWeights: { gpuNeedsChunking: false },
      },
    };
    let deferredCleanupCalls = 0;
    const origCompleteDeferredCleanup = CommandRecorder.prototype.completeDeferredCleanup;
    CommandRecorder.prototype.completeDeferredCleanup = async function wrappedCompleteDeferredCleanup(...args) {
      deferredCleanupCalls += 1;
      return origCompleteDeferredCleanup.apply(this, args);
    };
    try {
      await fn(device, () => deferredCleanupCalls);
    } finally {
      CommandRecorder.prototype.completeDeferredCleanup = origCompleteDeferredCleanup;
      configurePerfGuards({ allowGPUReadback: true, strictMode: false });
      destroyBufferPool(device);
      setDevice(null);
    }
  })();
}

// =========================================================================
// 1. All 5 coalesced happy paths
// =========================================================================

// Path 1: f16 wire (wireCast = true, odd element count = 3 -> byteLength=6, guardOffset=8, readbackSize=24)
await withDevice({}, async (device, getDeferredCleanups) => {
  const state = createState({ hiddenSize: 3, wireCast: true, hasLmHead: false });
  // Safe finite binary16 bit patterns (exponent bits != 0x7c00): 0x3c00 (1.0), 0x4000 (2.0), 0x4200 (3.0)
  const inputBytes = new Uint8Array(6);
  const inView = new DataView(inputBytes.buffer);
  inView.setUint16(0, 0x3c00, true);
  inView.setUint16(2, 0x4000, true);
  inView.setUint16(4, 0x4200, true);

  const result = await executePartitionLayers(
    state,
    { numTokens: 1, activationBytes: inputBytes.buffer },
    new AbortController().signal
  );

  assert.equal(device.submitCalls, 1, 'f16 wire coalesced path performs exactly 1 submit');
  assert.equal(device.onSubmittedWorkDoneCalls, 0, 'f16 wire coalesced path awaits 0 onSubmittedWorkDone');
  assert.equal(device.mapAsyncCalls.length, 1, 'f16 wire coalesced path performs exactly 1 mapAsync');
  assert.equal(device.mapAsyncCalls[0].offset, 0);
  assert.equal(device.mapAsyncCalls[0].size, 24, 'maps aligned guardOffset(8) + 16 status bytes');
  assert.equal(getDeferredCleanups(), 1, 'completeDeferredCleanup called exactly once');
  assert.equal(result.activationBytes.byteLength, 6, 'strips guard and returns exact 6 f16 wire bytes');
  assert.deepEqual(new Uint8Array(result.activationBytes), inputBytes);
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0, '0 active buffers remain');
  assert.ok(result.timing.encodeMs >= 0 && result.timing.submitWaitMs >= 0 && result.timing.activationReadbackMs >= 0);
  assert.equal(result.timing.gpuKernelsMs, null);
});

// Path 2: f32 (wireCast = false, non-final)
await withDevice({}, async (device, getDeferredCleanups) => {
  const state = createState({ hiddenSize: 4, activationDtype: 'f32', hasLmHead: false });
  const inputBytes = makeBytes(16, i => (i * 7 + 3) & 0xff);

  const result = await executePartitionLayers(
    state,
    { numTokens: 1, activationBytes: inputBytes.buffer },
    new AbortController().signal
  );

  assert.equal(device.submitCalls, 1);
  assert.equal(device.onSubmittedWorkDoneCalls, 0);
  assert.equal(device.mapAsyncCalls.length, 1);
  assert.equal(device.mapAsyncCalls[0].size, 16);
  assert.equal(getDeferredCleanups(), 1);
  assert.deepEqual(new Uint8Array(result.activationBytes), inputBytes);
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
});

// Path 3: two-f32 (wireCast = false, paired 8-byte stride, non-final)
await withDevice({}, async (device, getDeferredCleanups) => {
  const state = createState({
    hiddenSize: 4,
    activationDtype: 'f32',
    activationPrecision: 'two-f32',
    hasLmHead: false,
  });
  const inputBytes = makeBytes(32, i => (i * 11 + 5) & 0xff);

  const result = await executePartitionLayers(
    state,
    { numTokens: 1, activationBytes: inputBytes.buffer },
    new AbortController().signal
  );

  assert.equal(device.submitCalls, 1);
  assert.equal(device.onSubmittedWorkDoneCalls, 0);
  assert.equal(device.mapAsyncCalls.length, 1);
  assert.equal(device.mapAsyncCalls[0].size, 32);
  assert.equal(getDeferredCleanups(), 1);
  assert.deepEqual(new Uint8Array(result.activationBytes), inputBytes);
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
});

// Path 4: executing f16 (wireCast = false, odd element count = 3 -> byteLength=6, alignedSize=8)
await withDevice({}, async (device, getDeferredCleanups) => {
  const state = createState({
    hiddenSize: 3,
    activationDtype: 'f16',
    activationPrecision: 'f16',
    wireCast: false,
    hasLmHead: false,
  });
  const inputBytes = makeBytes(6, i => 0x10 + i);

  const result = await executePartitionLayers(
    state,
    { numTokens: 1, activationBytes: inputBytes.buffer },
    new AbortController().signal
  );

  assert.equal(device.submitCalls, 1);
  assert.equal(device.onSubmittedWorkDoneCalls, 0);
  assert.equal(device.mapAsyncCalls.length, 1);
  assert.equal(device.mapAsyncCalls[0].offset, 0);
  assert.equal(device.mapAsyncCalls[0].size, 8, 'odd f16 copy/map rounds up to 4-byte aligned size');
  assert.equal(getDeferredCleanups(), 1);
  assert.equal(result.activationBytes.byteLength, 6, 'returned ArrayBuffer sliced back to exact 6-byte payload');
  assert.deepEqual(new Uint8Array(result.activationBytes), inputBytes);
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
});

// Path 5: greedyArgmax (final partition)
await withDevice({}, async (device, getDeferredCleanups) => {
  const state = createState({ hiddenSize: 4, hasLmHead: true, currentSeqLen: 2 });
  harness.argmaxTokenId = 9;
  const inputBytes = makeBytes(16, i => i);

  const result = await executePartitionLayers(
    state,
    { numTokens: 1, activationBytes: inputBytes.buffer, greedyArgmax: { padTokenId: 0 } },
    new AbortController().signal
  );

  assert.equal(device.submitCalls, 1);
  assert.equal(device.onSubmittedWorkDoneCalls, 0);
  assert.equal(device.mapAsyncCalls.length, 1);
  assert.equal(device.mapAsyncCalls[0].size, 4);
  assert.equal(getDeferredCleanups(), 1);
  assert.equal(result.sampledTokenId, 9);
  assert.ok(result.sampledReadbackMs >= 0);
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
});

// =========================================================================
// 2. All 7 failure modes
// =========================================================================

// Failure 1: submit throws (non-final activation & greedyArgmax)
for (const hasLmHead of [false, true]) {
  await withDevice({ submitThrows: new Error('submit boom') }, async (device, getDeferredCleanups) => {
    const state = createState({ hiddenSize: 4, hasLmHead, currentSeqLen: 2 });
    const inputBytes = makeBytes(16, i => i);
    await assert.rejects(
      executePartitionLayers(
        state,
        {
          numTokens: 1,
          activationBytes: inputBytes.buffer,
          ...(hasLmHead ? { greedyArgmax: { padTokenId: 0 } } : {}),
        },
        new AbortController().signal
      ),
      /submit boom/
    );
    assert.equal(device.submitCalls, 1);
    assert.equal(device.mapAsyncCalls.length, 0);
    assert.equal(getDeferredCleanups(), 0);
    assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
  });
}

// Failure 2: mapAsync rejects -> onSubmittedWorkDone MUST settle before executePartitionLayers rejects;
// original map error preserved; pooled buffers discarded (not reused).
for (const hasLmHead of [false, true]) {
  const workDone = createDeferred();
  await withDevice({
    onMapAsync: async () => { throw new Error('map boom'); },
    onSubmittedWorkDoneHook: () => workDone.promise,
  }, async (device, getDeferredCleanups) => {
    const state = createState({ hiddenSize: 4, hasLmHead, currentSeqLen: 2 });
    const inputBytes = makeBytes(16, i => i);
    let settled = false;
    const runPromise = executePartitionLayers(
      state,
      {
        numTokens: 1,
        activationBytes: inputBytes.buffer,
        ...(hasLmHead ? { greedyArgmax: { padTokenId: 0 } } : {}),
      },
      new AbortController().signal
    ).then(
      () => { settled = true; },
      (err) => { settled = true; throw err; }
    );
    runPromise.catch(() => {});

    await flushEventLoop();
    assert.equal(device.onSubmittedWorkDoneCalls, 1, 'failure path awaits onSubmittedWorkDone');
    assert.equal(settled, false, 'executePartitionLayers waits for onSubmittedWorkDone before throwing');

    workDone.resolve();
    await assert.rejects(runPromise, /map boom/);
    assert.equal(getDeferredCleanups(), 1);
    const stats = getBufferPool(device).getStats();
    assert.equal(stats.activeBuffers, 0, '0 active buffers remain after mapAsync failure');
    assert.equal(stats.pooledBuffers, 0, 'pooled buffers were discarded, not returned to pool');
  });
}

// Failure 3: mapAsync rejects AND onSubmittedWorkDone rejects -> original map error preserved,
// completeDeferredCleanup({ discardPooled: true }) still runs, 0 active/pooled buffers.
await withDevice({
  onMapAsync: async () => { throw new Error('map primary error'); },
  onSubmittedWorkDoneHook: () => Promise.reject(new Error('queue secondary error')),
}, async (device, getDeferredCleanups) => {
  const state = createState({ hiddenSize: 4, hasLmHead: false });
  const inputBytes = makeBytes(16, i => i);

  await assert.rejects(
    executePartitionLayers(
      state,
      { numTokens: 1, activationBytes: inputBytes.buffer },
      new AbortController().signal
    ),
    /map primary error/
  );
  assert.ok(device.onSubmittedWorkDoneCalls >= 1, 'failure path calls onSubmittedWorkDone before discarding');
  assert.equal(getDeferredCleanups(), 1);
  const stats = getBufferPool(device).getStats();
  assert.equal(stats.activeBuffers, 0);
  assert.equal(stats.pooledBuffers, 0);
});

// Failure 4 (Real CommandRecorder + real BufferPool): enqueued validation task throws ->
// completeDeferredCleanup runs EXACTLY ONCE (not repeated in finally), original validation error
// preserved, 0 active buffers, pooled buffers discarded.
for (const hasLmHead of [false, true]) {
  await withDevice({}, async (device, getDeferredCleanups) => {
    const state = createState({ hiddenSize: 4, hasLmHead, currentSeqLen: 2 });
    const inputBytes = makeBytes(16, i => i);
    let enqueued = false;
    harness.onProcessLayer = ({ context }) => {
      if (!enqueued) {
        enqueued = true;
        context.recorder.enqueueValidationTask(async () => {
          throw new Error('validation task failed');
        });
      }
    };

    await assert.rejects(
      executePartitionLayers(
        state,
        {
          numTokens: 1,
          activationBytes: inputBytes.buffer,
          ...(hasLmHead ? { greedyArgmax: { padTokenId: 0 } } : {}),
        },
        new AbortController().signal
      ),
      /validation task failed/
    );
    assert.equal(getDeferredCleanups(), 1, 'completeDeferredCleanup called exactly once when validation task throws');
    const stats = getBufferPool(device).getStats();
    assert.equal(stats.activeBuffers, 0, '0 active buffers remain after validation failure');
    assert.equal(stats.pooledBuffers, 0, 'pooled buffers discarded on completion failure');
  });
}

// Failure 5a: Abort fires during mapAsync (mapAsync resolves) -> completeDeferredCleanup runs cleanly before throwing abort.
await withDevice({}, async (device, getDeferredCleanups) => {
  const controller = new AbortController();
  device.onMapAsync = async () => {
    controller.abort(new Error('aborted during map'));
  };
  const state = createState({ hiddenSize: 4, hasLmHead: false });
  const inputBytes = makeBytes(16, i => i);

  await assert.rejects(
    executePartitionLayers(
      state,
      { numTokens: 1, activationBytes: inputBytes.buffer },
      controller.signal
    ),
    /aborted during map/
  );
  assert.equal(device.onSubmittedWorkDoneCalls, 0);
  assert.equal(device.unmapCalls, 1);
  assert.equal(getDeferredCleanups(), 1);
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
});

// Failure 5a (f16 wire transport): Abort fires during mapAsync (mapAsync resolves) ->
// completeDeferredCleanup runs cleanly before throwing abort.
await withDevice({}, async (device, getDeferredCleanups) => {
  const controller = new AbortController();
  device.onMapAsync = async () => {
    controller.abort(new Error('wire aborted during map'));
  };
  const state = createState({ hiddenSize: 4, wireCast: true, hasLmHead: false });
  const inputBytes = new Uint8Array(8);
  new DataView(inputBytes.buffer).setUint16(0, 0x3c00, true);

  await assert.rejects(
    executePartitionLayers(
      state,
      { numTokens: 1, activationBytes: inputBytes.buffer },
      controller.signal
    ),
    /abort/i
  );
  assert.equal(device.onSubmittedWorkDoneCalls, 0);
  assert.equal(device.unmapCalls, 1);
  assert.equal(getDeferredCleanups(), 1);
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
});

// Failure 5b: Abort causes mapAsync to reject -> fallback waits onSubmittedWorkDone + discards pooled buffers.
for (const wireCast of [false, true]) {
  await withDevice({}, async (device, getDeferredCleanups) => {
    const controller = new AbortController();
    device.onMapAsync = async () => {
      controller.abort(new Error('aborted map rejection'));
      throw controller.signal.reason;
    };
    const state = createState({ hiddenSize: 4, wireCast, hasLmHead: false });
    const inputBytes = wireCast ? new Uint8Array(8) : makeBytes(16, i => i);

    await assert.rejects(
      executePartitionLayers(
        state,
        { numTokens: 1, activationBytes: inputBytes.buffer },
        controller.signal
      ),
      /abort/i
    );
    assert.ok(device.onSubmittedWorkDoneCalls >= 1, 'failure path calls onSubmittedWorkDone before discarding');
    assert.equal(getDeferredCleanups(), 1);
    assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
    assert.equal(getBufferPool(device).getStats().pooledBuffers, 0);
  });
}

// Failure 6: Finiteness guard fires on wireCast = true -> throws nonfinite error, 0 active buffers.
await withDevice({}, async (device, getDeferredCleanups) => {
  const state = createState({ hiddenSize: 4, wireCast: true, hasLmHead: false });
  harness.finitenessGuardWord = 1;
  const inputBytes = new Uint8Array(8);
  new DataView(inputBytes.buffer).setUint16(0, 0x3c00, true);

  await assert.rejects(
    executePartitionLayers(
      state,
      { numTokens: 1, activationBytes: inputBytes.buffer },
      new AbortController().signal
    ),
    /nonfinite or overflowing/
  );
  assert.equal(device.submitCalls, 1);
  assert.equal(device.onSubmittedWorkDoneCalls, 0);
  assert.equal(device.mapAsyncCalls.length, 1);
  assert.equal(getDeferredCleanups(), 1);
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
});

// Failure 7: allowReadback refused (both strictMode: false and strictMode: true) across
// non-final f32, non-final f16 wire, final greedyArgmax, and standalone readPartitionF16Boundary.
for (const strictMode of [false, true]) {
  const expectedPattern = strictMode ? /PerfGuard: GPU readback blocked/ : /GPU readback disabled/;
  for (const variant of ['f32', 'wireCast', 'greedyArgmax']) {
    await withDevice({}, async (device, getDeferredCleanups) => {
      configurePerfGuards({ allowGPUReadback: false, strictMode });
      const state = createState({
        hiddenSize: 4,
        wireCast: variant === 'wireCast',
        hasLmHead: variant === 'greedyArgmax',
        currentSeqLen: 2,
      });
      const inputBytes = variant === 'wireCast' ? new Uint8Array(8) : makeBytes(16, i => i);

      await assert.rejects(
        executePartitionLayers(
          state,
          {
            numTokens: 1,
            activationBytes: inputBytes.buffer,
            ...(variant === 'greedyArgmax' ? { greedyArgmax: { padTokenId: 0 } } : {}),
          },
          new AbortController().signal
        ),
        expectedPattern
      );
      assert.equal(device.submitCalls, 0, `${variant} strictMode=${strictMode}: 0 submits`);
      assert.equal(device.mapAsyncCalls.length, 0, `${variant} strictMode=${strictMode}: 0 mapAsync`);
      assert.equal(
        device.createdBuffers.filter(b => (b.usage & GPUBufferUsage.MAP_READ) !== 0).length,
        0,
        `${variant} strictMode=${strictMode}: 0 staging buffers created`
      );
      assert.equal(getDeferredCleanups(), 0);
      assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
    });
  }

  await withDevice({}, async (device, getDeferredCleanups) => {
    configurePerfGuards({ allowGPUReadback: false, strictMode });
    const input = acquireBuffer(16, undefined, 'standalone_wire_input');
    try {
      await assert.rejects(
        readPartitionF16Boundary(input, [1, 1, 4], new AbortController().signal),
        expectedPattern
      );
      assert.equal(device.submitCalls, 0);
      assert.equal(device.mapAsyncCalls.length, 0);
      assert.equal(getDeferredCleanups(), 0);
    } finally {
      releaseBuffer(input);
    }
    assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
  });
}

// =========================================================================
// 3. Non-coalesced path preservation (profiler enabled, recordLayers = false)
// =========================================================================

// Profiler enabled on non-final activation -> uses submitAndWait (not coalesced deferred submit).
await withDevice({}, async (device, getDeferredCleanups) => {
  const state = createState({ hiddenSize: 4, hasLmHead: false, profilerEnabled: true });
  const inputBytes = makeBytes(16, i => i + 1);

  const result = await executePartitionLayers(
    state,
    { numTokens: 1, activationBytes: inputBytes.buffer },
    new AbortController().signal
  );

  assert.equal(device.submitCalls, 2, 'profiler path keeps separate submitAndWait + readBuffer submits');
  assert.equal(device.onSubmittedWorkDoneCalls, 1, 'profiler path keeps submitAndWait');
  assert.equal(getDeferredCleanups(), 0, 'profiler path does not use deferred cleanup');
  assert.deepEqual(new Uint8Array(result.activationBytes), inputBytes);
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
});

// Profiler enabled on non-final activation + allocation failure on 'resident_partition_output':
// original error propagates, 0 active pooled buffers remain, and no buffer is released twice.
await withDevice({}, async (device, getDeferredCleanups) => {
  const state = createState({ hiddenSize: 4, hasLmHead: false, profilerEnabled: true });
  const inputBytes = makeBytes(16, i => i + 1);
  const pool = getBufferPool(device);
  const originalAcquire = pool.acquire;
  const originalRelease = pool.release;
  let injectedCount = 0;
  let releaseCount = 0;
  pool.release = function (buffer) {
    assert.ok(isBufferActive(buffer), 'resident_partition_output allocation failure must not release a buffer twice');
    releaseCount += 1;
    return originalRelease.call(this, buffer);
  };
  pool.acquire = function (size, usage, label) {
    if (label === 'resident_partition_output') {
      injectedCount += 1;
      throw new Error('injected-resident-partition-output-failure');
    }
    return originalAcquire.call(this, size, usage, label);
  };
  try {
    await assert.rejects(
      executePartitionLayers(
        state,
        { numTokens: 1, activationBytes: inputBytes.buffer },
        new AbortController().signal
      ),
      /injected-resident-partition-output-failure/
    );
  } finally {
    pool.acquire = originalAcquire;
    pool.release = originalRelease;
  }
  assert.equal(injectedCount, 1, 'profiler-on non-final partition must reach resident_partition_output allocation');
  assert.ok(releaseCount > 0, 'abort cleanup must release temporary buffers acquired before resident_partition_output');
  assert.equal(device.submitCalls, 0, 'allocation failure before submit must not submit commands');
  assert.equal(getDeferredCleanups(), 0, 'profiler path does not use deferred cleanup');
  assert.equal(pool.getStats().activeBuffers, 0, 'allocation failure must leak zero active pooled buffers');
});

// Profiler enabled on final greedyArgmax -> uses submitAndWait + dedicated argmaxStaging.
await withDevice({}, async (device, getDeferredCleanups) => {
  const state = createState({ hiddenSize: 4, hasLmHead: true, profilerEnabled: true, currentSeqLen: 2 });
  harness.argmaxTokenId = 5;
  const inputBytes = makeBytes(16, i => i);

  const result = await executePartitionLayers(
    state,
    { numTokens: 1, activationBytes: inputBytes.buffer, greedyArgmax: { padTokenId: 0 } },
    new AbortController().signal
  );

  assert.equal(device.submitCalls, 1);
  assert.equal(device.onSubmittedWorkDoneCalls, 1, 'profiler greedyArgmax keeps submitAndWait');
  assert.equal(getDeferredCleanups(), 0);
  assert.equal(result.sampledTokenId, 5);
  const dedicatedArgmax = device.createdBuffers.filter(b => b.label === 'resident_partition_argmax_readback');
  assert.equal(dedicatedArgmax.length, 1);
  assert.equal(dedicatedArgmax[0].destroyed, true);
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
});

// recordLayers = false (defaultDisableCommandBatching: true) -> preserves direct path + readPartitionF16Boundary.
await withDevice({}, async (device, getDeferredCleanups) => {
  const state = createState({
    hiddenSize: 4,
    wireCast: true,
    hasLmHead: false,
    defaultDisableCommandBatching: true,
  });
  const inputBytes = new Uint8Array(8);
  const view = new DataView(inputBytes.buffer);
  view.setUint16(0, 0x3c00, true);
  view.setUint16(2, 0x4000, true);
  view.setUint16(4, 0x4200, true);
  view.setUint16(6, 0x4400, true);

  const result = await executePartitionLayers(
    state,
    { numTokens: 1, activationBytes: inputBytes.buffer },
    new AbortController().signal
  );

  // Carry submitAndWait (1 submit + 1 wait) + standalone readPartitionF16Boundary (1 deferred submit + 0 waits) + finally direct wait
  assert.equal(device.submitCalls, 2);
  assert.ok(device.onSubmittedWorkDoneCalls >= 1);
  assert.equal(getDeferredCleanups(), 1, 'standalone readPartitionF16Boundary uses deferred cleanup');
  assert.deepEqual(new Uint8Array(result.activationBytes), inputBytes);
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
});

// =========================================================================
// 4. Standalone readPartitionF16Boundary
// =========================================================================

// Happy path: 1 submit, 0 onSubmittedWorkDone, 1 mapAsync, exact wire bytes.
await withDevice({}, async (device, getDeferredCleanups) => {
  const input = acquireBuffer(16, undefined, 'standalone_f16_in');
  const inView = new DataView(input.bytes.buffer, input.bytes.byteOffset, 16);
  inView.setUint32(0, 0x3c00, true);
  inView.setUint32(4, 0x4000, true);
  inView.setUint32(8, 0x4200, true);
  inView.setUint32(12, 0x4400, true);

  try {
    const out = await readPartitionF16Boundary(input, [1, 1, 4], new AbortController().signal);
    assert.equal(device.submitCalls, 1);
    assert.equal(device.onSubmittedWorkDoneCalls, 0);
    assert.equal(device.mapAsyncCalls.length, 1);
    assert.equal(getDeferredCleanups(), 1);
    assert.equal(out.byteLength, 8);
    const outView = new DataView(out);
    assert.deepEqual(
      [outView.getUint16(0, true), outView.getUint16(2, true), outView.getUint16(4, true), outView.getUint16(6, true)],
      [0x3c00, 0x4000, 0x4200, 0x4400]
    );
  } finally {
    releaseBuffer(input);
  }
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
});

// Finiteness guard failure on standalone readPartitionF16Boundary.
await withDevice({}, async (device, getDeferredCleanups) => {
  harness.finitenessGuardWord = 2;
  const input = acquireBuffer(16, undefined, 'standalone_f16_nonfinite');
  try {
    await assert.rejects(
      readPartitionF16Boundary(input, [1, 1, 4], new AbortController().signal),
      /nonfinite or overflowing/
    );
    assert.equal(device.submitCalls, 1);
    assert.equal(device.onSubmittedWorkDoneCalls, 0);
    assert.equal(getDeferredCleanups(), 1);
  } finally {
    releaseBuffer(input);
  }
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
});

// mapAsync failure on standalone readPartitionF16Boundary: awaits gated onSubmittedWorkDone before throwing,
// preserves original map error, discards pooled buffers.
{
  const workDone = createDeferred();
  await withDevice({
    onMapAsync: async () => { throw new Error('standalone map boom'); },
    onSubmittedWorkDoneHook: () => workDone.promise,
  }, async (device, getDeferredCleanups) => {
    const input = acquireBuffer(16, undefined, 'standalone_f16_map_fail');
    try {
      let settled = false;
      const runPromise = readPartitionF16Boundary(input, [1, 1, 4], new AbortController().signal).then(
        () => { settled = true; },
        (err) => { settled = true; throw err; }
      );
      runPromise.catch(() => {});

      await flushEventLoop();
      assert.equal(device.onSubmittedWorkDoneCalls, 1);
      assert.equal(settled, false);

      workDone.resolve();
      await assert.rejects(runPromise, /standalone map boom/);
      assert.equal(getDeferredCleanups(), 1);
    } finally {
      releaseBuffer(input);
    }
    const stats = getBufferPool(device).getStats();
    assert.equal(stats.activeBuffers, 0);
  });
}

// Abort during mapAsync on standalone readPartitionF16Boundary (mapAsync resolves) ->
// completeDeferredCleanup runs cleanly before throwing abort.
await withDevice({}, async (device, getDeferredCleanups) => {
  const controller = new AbortController();
  device.onMapAsync = async () => {
    controller.abort(new Error('standalone aborted during map'));
  };
  const input = acquireBuffer(16, undefined, 'standalone_f16_abort');
  try {
    await assert.rejects(
      readPartitionF16Boundary(input, [1, 1, 4], controller.signal),
      /abort/i
    );
    assert.equal(device.submitCalls, 1);
    assert.equal(device.onSubmittedWorkDoneCalls, 0);
    assert.equal(device.unmapCalls, 1);
    assert.equal(getDeferredCleanups(), 1);
    // Only the caller-owned input buffer remains active before caller releases it.
    assert.equal(getBufferPool(device).getStats().activeBuffers, 1);
  } finally {
    releaseBuffer(input);
  }
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
});

// Abort causes mapAsync to reject on standalone readPartitionF16Boundary ->
// awaits onSubmittedWorkDone and discards pooled buffers.
await withDevice({}, async (device, getDeferredCleanups) => {
  const controller = new AbortController();
  device.onMapAsync = async () => {
    controller.abort(new Error('standalone aborted map rejection'));
    throw controller.signal.reason;
  };
  const input = acquireBuffer(16, undefined, 'standalone_f16_abort_reject');
  try {
    await assert.rejects(
      readPartitionF16Boundary(input, [1, 1, 4], controller.signal),
      /abort/i
    );
    assert.ok(device.onSubmittedWorkDoneCalls >= 1);
    assert.equal(getDeferredCleanups(), 1);
    assert.equal(getBufferPool(device).getStats().activeBuffers, 1);
    assert.equal(getBufferPool(device).getStats().pooledBuffers, 0);
  } finally {
    releaseBuffer(input);
  }
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
});

// mapAsync + onSubmittedWorkDone both fail on standalone readPartitionF16Boundary: original map error preserved.
await withDevice({
  onMapAsync: async () => { throw new Error('standalone map primary'); },
  onSubmittedWorkDoneHook: () => Promise.reject(new Error('standalone queue secondary')),
}, async (device, getDeferredCleanups) => {
  const input = acquireBuffer(16, undefined, 'standalone_f16_dual_fail');
  try {
    await assert.rejects(
      readPartitionF16Boundary(input, [1, 1, 4], new AbortController().signal),
      /standalone map primary/
    );
    assert.ok(device.onSubmittedWorkDoneCalls >= 1, 'standalone dual failure calls onSubmittedWorkDone before discarding');
    assert.equal(getDeferredCleanups(), 1);
  } finally {
    releaseBuffer(input);
  }
  assert.equal(getBufferPool(device).getStats().activeBuffers, 0);
});

console.log('partition-wait-coalescing.test: ok');
