import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import { configurePerfGuards } from '../../src/debug/perf-guards.js';
import { createWeightBuffer, createCpuWeightBuffer, createSplitWeightBuffer } from '../../src/gpu/weight-buffer.js';
import { createOrderedLayerPartitionPlan, hashLayerPartitionPlan } from '../../src/inference/pipelines/text/execution/layer-partition-contract.js';
import { hashPartitionGeneration } from '../../src/partitions.js';
import { resolveResidentPartitionAllocation } from '../../src/inference/pipelines/text/partitions/resident-partition-contract.js';
import { resolveGenerationOptions } from '../../src/config/generation-contract.js';
import { createBundledIncrementalDecoder } from '../../src/inference/tokenizers/bundled/incremental-decoder.js';

// Part 1: Unit contract for canRecordPartitionLogits + single-submit recorded logits / 4-byte greedy argmax
// in partition-execution.js (injected GPU ports only; numerical GPU parity is covered separately in unit-webgpu).
const prevGPUBufferUsage = globalThis.GPUBufferUsage;
const prevGPUMapMode = globalThis.GPUMapMode;
globalThis.GPUBufferUsage = prevGPUBufferUsage ?? { COPY_DST: 0x0008, MAP_READ: 0x0001, STORAGE: 0x0080, COPY_SRC: 0x0004 };
globalThis.GPUMapMode = prevGPUMapMode ?? { READ: 0x0001 };

const execTarget = new URL('../../src/inference/pipelines/text/partitions/partition-execution.js', import.meta.url).href;
const residentTarget = new URL('../../src/inference/pipelines/text/partitions/resident-partition.js', import.meta.url).href;

let probe;
globalThis.partitionRecordedProbe = {
  acquire(size, _usage, label = 'pool') {
    const buffer = { size, label, bytes: new Uint8Array(size), __dopplerFakeGPUBuffer: true };
    probe.live.add(buffer);
    return buffer;
  },
  createStagingBuffer(size) {
    const buf = {
      size,
      label: 'staging_read',
      bytes: new Uint8Array(size),
      __dopplerFakeGPUBuffer: true,
      mapped: false,
      destroyed: false,
      async mapAsync(_mode, _offset = 0, _len = size) {
        probe.mapAsyncCalls++;
        if (probe.fail === 'map') throw new Error('map failed');
        if (probe.fail === 'abort-after-submit') probe.controller.abort();
        this.mapped = true;
      },
      getMappedRange(offset = 0, len = size) {
        return this.bytes.buffer.slice(offset, offset + len);
      },
      unmap() {
        assert.equal(this.mapped, true, 'unmap called only when mapped');
        this.mapped = false;
        probe.stagingUnmapped++;
      },
      destroy() {
        if (!this.destroyed) {
          this.destroyed = true;
          probe.stagingDestroyed++;
        }
      },
    };
    probe.live.add(buf);
    probe.stagingBuffers.push(buf);
    return buf;
  },
  release(buffer) {
    assert(probe.live.delete(buffer), 'owned buffer released exactly once');
    probe.released.push(buffer);
  },
  discard(buffer) {
    assert(probe.live.delete(buffer), 'owned buffer discarded exactly once');
    probe.discarded.push(buffer);
  },
  recorder() {
    const owned = new Set();
    let deferredOwned = null;
    let submitted = false;
    return {
      device: {
        createBuffer({ size, usage, label }) {
          const buf = {
            size,
            usage,
            label,
            bytes: new Uint8Array(size),
            mapped: false,
            destroyed: false,
            async mapAsync() {
              probe.mapAsyncCalls++;
              if (probe.fail === 'map') throw new Error('map failed');
              this.mapped = true;
            },
            getMappedRange(offset = 0, len = size) {
              return this.bytes.buffer.slice(offset, offset + len);
            },
            unmap() {
              assert.equal(this.mapped, true, 'unmap called only when mapped');
              this.mapped = false;
              probe.stagingUnmapped++;
            },
            destroy() {
              if (!this.destroyed) {
                this.destroyed = true;
                probe.stagingDestroyed++;
              }
            },
          };
          probe.stagingBuffers.push(buf);
          return buf;
        },
        queue: {
          async onSubmittedWorkDone() {
            probe.queueWaits++;
          },
        },
      },
      trackTemporaryBuffer(buffer) {
        assert(!submitted, 'cannot track temporary buffer after submit');
        owned.add(buffer);
      },
      getStats: () => ({ submitted, dispatches: [] }),
      getEncoder: () => ({
        copyBufferToBuffer(source, sourceOffset, destination, destinationOffset, size) {
          probe.copies.push({ size, toStaging: probe.stagingBuffers.includes(destination) });
          destination.bytes.set(source.bytes.subarray(sourceOffset, sourceOffset + size), destinationOffset);
        },
      }),
      submit(options = {}) {
        submitted = true;
        probe.submits++;
        const cleanup = options.cleanup ?? 'queue';
        if (probe.fail === 'submit') {
          for (const buffer of owned) globalThis.partitionRecordedProbe.release(buffer);
          owned.clear();
          throw new Error('submit failed');
        }
        if (cleanup === 'deferred') {
          deferredOwned = [...owned];
          owned.clear();
          return;
        }
        for (const buffer of owned) globalThis.partitionRecordedProbe.release(buffer);
        owned.clear();
      },
      async completeDeferredCleanup(options = {}) {
        probe.deferredCleanups++;
        const discardPooled = options.discardPooled === true;
        if (deferredOwned) {
          const list = deferredOwned;
          deferredOwned = null;
          for (const buffer of list) {
            if (discardPooled) globalThis.partitionRecordedProbe.discard(buffer);
            else globalThis.partitionRecordedProbe.release(buffer);
          }
        }
      },
      async submitAndWait() {
        submitted = true;
        probe.submits++;
        probe.submitAndWaits++;
        for (const buffer of owned) globalThis.partitionRecordedProbe.release(buffer);
        owned.clear();
        if (probe.fail === 'submit') throw new Error('submit failed');
        if (probe.fail === 'abort-after-submit') probe.controller.abort();
      },
      resolveProfileTimings: async () => null,
      async abort() {
        for (const buffer of owned) globalThis.partitionRecordedProbe.release(buffer);
        owned.clear();
      },
    };
  },
  layer(_layer, previous, _tokens, _prefill, context) {
    const out = globalThis.partitionRecordedProbe.acquire(previous.size);
    out.bytes.set(previous.bytes);
    context.recorder?.trackTemporaryBuffer(out);
    return out;
  },
  async recordLogitsGPU(recorder, hidden, numTokens, _weights, _config, _diag, options) {
    probe.recordLogitsCalls.push({ hidden, numTokens, options });
    if (probe.fail === 'record-logits') throw new Error('record logits failed');
    const dtype = probe.recordedDtype ?? 'f32';
    const vocabSize = probe.vocabSize ?? 16;
    const buf = globalThis.partitionRecordedProbe.acquire(vocabSize * (dtype === 'f16' ? 2 : 4));
    probe.lastLogitsBuf = buf;
    return { logitsBuffer: buf, vocabSize, logitsDtype: dtype };
  },
  async castF16ToF32(_recorder, tensor) {
    probe.castCalls++;
    const count = tensor.shape.reduce((a, b) => a * b, 1);
    return { buffer: globalThis.partitionRecordedProbe.acquire(count * 4), dtype: 'f32' };
  },
  async recordArgmax(_recorder, logitsBuffer, vocabSize, options) {
    probe.argmaxCalls.push({ logitsBuffer, vocabSize, options });
    if (probe.fail === 'argmax') throw new Error('argmax failed');
    const out = globalThis.partitionRecordedProbe.acquire(4);
    new DataView(out.bytes.buffer).setUint32(0, probe.argmaxTokenId ?? 7, true);
    return out;
  },
  async computeLogits() {
    probe.computeLogitsCalls++;
    return { logitsBuffer: globalThis.partitionRecordedProbe.acquire(64), vocabSize: 16 };
  },
  readBuffer: async (buffer, size) => {
    probe.readBufferCalls++;
    return buffer.bytes.slice(0, size).buffer;
  },
};

let residentFixture;
globalThis.partitionResidentProbe = {
  create(owner) {
    return { state: { index: owner.modelPartition.index, currentSeqLen: 0, decodeStepCount: 0 }, close() {} };
  },
  async execute(state, input) {
    residentFixture.calls.push({ index: state.index, currentSeqLen: state.currentSeqLen, input });
    if (state.index === 0) {
      return { activationBytes: new ArrayBuffer(input.numTokens * 16), timing: { inputUploadMs: 0, encodeMs: 0, submitWaitMs: 0, activationReadbackMs: 0, logitsMs: 0, gpuKernelsMs: null } };
    }
    if (input.greedyArgmax) {
      return {
        sampledTokenId: residentFixture.sampledTokenId ?? 2,
        sampledReadbackMs: 0.15,
        timing: { inputUploadMs: 0, encodeMs: 0, submitWaitMs: 0, activationReadbackMs: 0, logitsMs: 0, gpuKernelsMs: null },
      };
    }
    const logits = Float32Array.from(residentFixture.logits ?? [12, 11, 10, 10]);
    return {
      logits: { logitsBuffer: logits, vocabSize: logits.length },
      timing: { inputUploadMs: 0, encodeMs: 0, submitWaitMs: 0, activationReadbackMs: 0, logitsMs: 0, gpuKernelsMs: null },
    };
  },
  async readBuffer(buf) {
    residentFixture.readBufferCalls++;
    return buf.buffer;
  },
};

const execMods = {
  '../../../../gpu/command-recorder.js': 'export const createCommandRecorder = () => partitionRecordedProbe.recorder();',
  '../../../../memory/buffer-pool.js': `export const acquireBuffer = (...a) => partitionRecordedProbe.acquire(...a);
    export const createStagingBuffer = s => partitionRecordedProbe.createStagingBuffer(s);
    export const releaseBuffer = b => partitionRecordedProbe.release(b);
    export const discardBuffer = b => partitionRecordedProbe.discard(b);
    export const uploadData = (b, src) => b.bytes.set(ArrayBuffer.isView(src) ? new Uint8Array(src.buffer, src.byteOffset, src.byteLength) : new Uint8Array(src));
    export const readBuffer = (...a) => partitionRecordedProbe.readBuffer(...a);`,
  '../../../../gpu/kernels/cast.js': `export const recordCastF16ToF32 = (...a) => partitionRecordedProbe.castF16ToF32(...a);
    export const castF16ToF32 = (...a) => partitionRecordedProbe.castF16ToF32(null, ...a);`,
  '../execution/layer.js': 'export const processLayer = (...a) => partitionRecordedProbe.layer(...a);',
  '../generator/session/session-context.js': 'export const buildLayerContext = (state, recorder) => ({ state, recorder, currentSeqLen: state.currentSeqLen });',
  '../execution/layer-partition-contract.js': `export { validateActivationTensorShape, getPartitionActivationContract } from '${new URL('../../src/inference/pipelines/text/execution/layer-partition-contract.js', import.meta.url).href}';
    export const resolveLayerPartition = () => ({ layerRange: [0, 1], hasEmbedding: false, hasLmHead: true });`,
  '../logits/logits-config.js': `export const getLogitsWeights = () => partitionRecordedProbe.weights;
    export const getLogitsConfig = (_state, phase) => ({ ...partitionRecordedProbe.config, executionPhase: phase });`,
  '../logits/index.js': 'export const computeLogits = (...a) => partitionRecordedProbe.computeLogits(...a);',
  '../logits/gpu.js': 'export const recordLogitsGPU = (...a) => partitionRecordedProbe.recordLogitsGPU(...a);',
  '../../../../gpu/kernels/sample.js': 'export const recordArgmax = (...a) => partitionRecordedProbe.recordArgmax(...a);',
};

const residentMods = {
  './partition-execution.js': 'export const assertPartitionExecutionSupported = () => {}; export const executePartitionLayers = (...a) => partitionResidentProbe.execute(...a);',
  './partition-attempt.js': 'export const createPartitionAttempt = owner => partitionResidentProbe.create(owner);',
  './resident-pipeline-preparation.js': 'export const prepareResidentPartitionPipelines = async () => ({ schema: "doppler.resident-pipeline-preparation/v1", complete: true, count: 0, durationMs: 0, pipelines: [], lazy: [] });',
  '../../../../memory/buffer-pool.js': 'export const readBuffer = (...a) => partitionResidentProbe.readBuffer(...a); export const releaseBuffer = () => {};',
};

const hooks = registerHooks({
  resolve(specifier, context, next) {
    if (context.parentURL === execTarget && execMods[specifier]) {
      return { url: `data:text/javascript,${encodeURIComponent(execMods[specifier])}`, shortCircuit: true };
    }
    if (context.parentURL === residentTarget && residentMods[specifier]) {
      return { url: `data:text/javascript,${encodeURIComponent(residentMods[specifier])}`, shortCircuit: true };
    }
    return next(specifier, context);
  },
});

try {
  const { canRecordPartitionLogits, executePartitionLayers } = await import(execTarget);
  const { createResidentPartitionSession } = await import(residentTarget);

  // 1. canRecordPartitionLogits eligibility matrix.
  const fakeGpuBuf = { size: 64, __dopplerFakeGPUBuffer: true };
  const gpuWeight = createWeightBuffer(fakeGpuBuf, 'f16', 'row', [16, 4], 'lm_head');
  const cpuWeight = createCpuWeightBuffer(new Float32Array(64), 'f32', 'row', [16, 4], 'lm_head_cpu');
  const splitWeight = createSplitWeightBuffer([{ buffer: fakeGpuBuf, rowStart: 0, rowCount: 16 }], 'f16', 'row', [16, 4], 'lm_head_split');
  const baseCfg = { normalizationType: 'rmsnorm', largeWeights: { enabled: false } };

  assert.equal(canRecordPartitionLogits({ finalNorm: fakeGpuBuf, lmHead: fakeGpuBuf }, baseCfg), true);
  assert.equal(canRecordPartitionLogits({ finalNorm: fakeGpuBuf, lmHead: gpuWeight }, baseCfg), true);
  assert.equal(canRecordPartitionLogits({ finalNorm: null, lmHead: gpuWeight }, { ...baseCfg, hyperConnections: { streamCount: 2 } }), true);
  assert.equal(canRecordPartitionLogits({ finalNorm: fakeGpuBuf, lmHead: gpuWeight }, { ...baseCfg, activationPrecision: 'two-f32' }), true);
  assert.equal(canRecordPartitionLogits(null, baseCfg), false);
  assert.equal(canRecordPartitionLogits({ finalNorm: fakeGpuBuf, lmHead: gpuWeight }, null), false);
  assert.equal(canRecordPartitionLogits({ finalNorm: null, lmHead: gpuWeight }, baseCfg), false);
  assert.equal(canRecordPartitionLogits({ finalNorm: fakeGpuBuf, lmHead: null }, baseCfg), false);
  assert.equal(canRecordPartitionLogits({ finalNorm: fakeGpuBuf, lmHead: cpuWeight }, baseCfg), false);
  assert.equal(canRecordPartitionLogits({ finalNorm: fakeGpuBuf, lmHead: splitWeight }, baseCfg), false);
  assert.equal(canRecordPartitionLogits({ finalNorm: fakeGpuBuf, lmHead: new Float32Array(64) }, baseCfg), false);
  assert.equal(canRecordPartitionLogits({ finalNorm: fakeGpuBuf, lmHead: gpuWeight }, { ...baseCfg, normalizationType: 'layernorm' }), false);
  assert.equal(canRecordPartitionLogits({ finalNorm: fakeGpuBuf, lmHead: gpuWeight }, { ...baseCfg, largeWeights: { gpuNeedsChunking: true } }), false);

  const makeState = () => ({
    useGPU: true,
    manifest: {},
    modelPartition: { plan: { activationDtype: 'f32' } },
    modelConfig: {
      hiddenSize: 4,
      vocabSize: 16,
      useMoE: false,
      numKvSharedLayers: 0,
      hiddenSizePerLayerInput: null,
      decodeStrategy: 'incremental',
      causalAttention: true,
    },
    currentSeqLen: 4,
    kvCache: { maxSeqLen: 32 },
    executionPlanState: { primaryPlan: { activationDtype: 'f32', finitenessGuardEnabled: false, defaultDisableCommandBatching: false } },
    resolvedRuntimeSession: { runtime: { session: { intermediatePrecision: 'f32' } } },
    runtimeConfig: {
      shared: { debug: { profiler: { enabled: false }, probes: null } },
      inference: { session: { usePostFfnNextInputRMSNormPairFusion: false, prefillChunkLayers: 4, prefillTokenChunkSize: null } },
    },
  });

  const resetProbe = (extra = {}) => {
    probe = {
      live: new Set(),
      released: [],
      discarded: [],
      lastLogitsBuf: null,
      submits: 0,
      submitAndWaits: 0,
      queueWaits: 0,
      mapAsyncCalls: 0,
      deferredCleanups: 0,
      copies: [],
      recordLogitsCalls: [],
      argmaxCalls: [],
      computeLogitsCalls: 0,
      readBufferCalls: 0,
      castCalls: 0,
      stagingBuffers: [],
      stagingUnmapped: 0,
      stagingDestroyed: 0,
      controller: new AbortController(),
      ...extra,
    };
    globalThis.partitionRecordedProbe.weights = { finalNorm: fakeGpuBuf, lmHead: gpuWeight };
    globalThis.partitionRecordedProbe.config = baseCfg;
  };

  // 2. Part A: single compute submit for batched decode logits (no carry copy, no computeLogits fallback).
  resetProbe();
  {
    const res = await executePartitionLayers(makeState(), { numTokens: 1, activationBytes: new ArrayBuffer(16) }, probe.controller.signal);
    assert.equal(probe.submits, 1, 'Part A batches layers + logits into 1 compute submit');
    assert.equal(probe.computeLogitsCalls, 0);
    assert.equal(probe.recordLogitsCalls.length, 1);
    assert.deepEqual(probe.recordLogitsCalls[0].options, { applySoftcap: true });
    assert.equal(probe.copies.length, 0, 'Part A skips redundant hidden->output carry copy');
    assert.equal(res.logits.logitsDtype, 'f32');
    globalThis.partitionRecordedProbe.release(res.logits.logitsBuffer);
    assert.equal(probe.live.size, 0, 'Part A settles every temporary buffer');
  }

  // Part A defensive f16 -> f32 cast parity.
  resetProbe({ recordedDtype: 'f16' });
  {
    const res = await executePartitionLayers(makeState(), { numTokens: 1, activationBytes: new ArrayBuffer(16) }, probe.controller.signal);
    assert.equal(probe.castCalls, 1);
    assert.equal(res.logits.logitsDtype, 'f32');
    globalThis.partitionRecordedProbe.release(res.logits.logitsBuffer);
    assert.equal(probe.live.size, 0);
  }

  // Part A abort after confirmed completion releases logitsBuffer to pool;
  // submit completion failure discards (quarantines) logitsBuffer instead of re-pooling.
  resetProbe({ fail: 'abort-after-submit' });
  await assert.rejects(
    executePartitionLayers(makeState(), { numTokens: 1, activationBytes: new ArrayBuffer(16) }, probe.controller.signal),
    /abort/i
  );
  assert.equal(probe.live.size, 0, 'Part A abort-after-submit settles every buffer');
  assert.ok(probe.released.includes(probe.lastLogitsBuf), 'post-completion abort releases logitsBuffer to pool');
  assert.equal(probe.discarded.length, 0, 'post-completion abort does not discard confirmed logitsBuffer');

  resetProbe({ fail: 'submit' });
  await assert.rejects(
    executePartitionLayers(makeState(), { numTokens: 1, activationBytes: new ArrayBuffer(16) }, probe.controller.signal),
    /submit failed/
  );
  assert.equal(probe.live.size, 0, 'Part A submit failure settles every buffer');
  assert.ok(probe.discarded.includes(probe.lastLogitsBuf), 'unconfirmed submit completion discards external logitsBuffer');
  assert.ok(!probe.released.includes(probe.lastLogitsBuf), 'unconfirmed submit completion never re-pools external logitsBuffer');

  resetProbe({ fail: 'record-logits' });
  await assert.rejects(
    executePartitionLayers(makeState(), { numTokens: 1, activationBytes: new ArrayBuffer(16) }, probe.controller.signal),
    /record logits failed/
  );
  assert.equal(probe.live.size, 0, 'Part A pre-submit failure settles every buffer');
  assert.equal(probe.discarded.length, 0);

  // 3. Part B: single total submit with 4-byte greedy GPU argmax readback.
  resetProbe({ argmaxTokenId: 5 });
  {
    const res = await executePartitionLayers(
      makeState(),
      { numTokens: 1, activationBytes: new ArrayBuffer(16), greedyArgmax: { padTokenId: 0 } },
      probe.controller.signal
    );
    assert.equal(probe.submits, 1, 'Part B executes layers + logits + argmax + 4B copy in 1 total submit');
    assert.equal(probe.submitAndWaits, 0, 'Part B coalesced path avoids awaited submitAndWait');
    assert.equal(probe.queueWaits, 0, 'Part B coalesced path avoids awaited onSubmittedWorkDone');
    assert.equal(probe.mapAsyncCalls, 1, 'Part B performs 1 terminal mapAsync');
    assert.equal(probe.deferredCleanups, 1, 'Part B completes deferred cleanup once');
    assert.equal(probe.readBufferCalls, 0, 'Part B does not call readBuffer');
    assert.equal(probe.computeLogitsCalls, 0);
    assert.equal(probe.recordLogitsCalls.length, 1);
    assert.deepEqual(probe.recordLogitsCalls[0].options, { applySoftcap: true });
    assert.equal(probe.argmaxCalls.length, 1);
    assert.deepEqual(probe.argmaxCalls[0].options, {
      padTokenId: 0,
      logitSoftcap: null,
      logitsDtype: 'f32',
      outputIndex: 0,
    });
    assert.deepEqual(probe.copies, [{ size: 4, toStaging: true }]);
    assert.equal(probe.stagingUnmapped, 1);
    assert.ok(probe.released.includes(probe.stagingBuffers[0]), 'Part B returns pooled staging buffer to pool');
    assert.equal(res.sampledTokenId, 5);
    assert.equal(typeof res.sampledReadbackMs, 'number');
    assert.equal(probe.live.size, 0, 'Part B settles every buffer including logits, sampleOut, and staging');
  }

  // Part B perf-guard readback blocking (both non-strict false and strictMode throw):
  // blocked attempts must never submit, allocate/map staging, or leak pooled buffers.
  for (const [strictMode, pattern] of [[false, /GPU readback disabled for sampling/], [true, /PerfGuard: GPU readback blocked/]]) {
    resetProbe({ argmaxTokenId: 5 });
    configurePerfGuards({ allowGPUReadback: false, strictMode });
    try {
      await assert.rejects(
        executePartitionLayers(
          makeState(),
          { numTokens: 1, activationBytes: new ArrayBuffer(16), greedyArgmax: { padTokenId: 0 } },
          probe.controller.signal
        ),
        pattern
      );
      assert.equal(probe.submits, 0, `strictMode=${strictMode}: blocked Part B must not submit`);
      assert.equal(probe.stagingBuffers.length, 0, `strictMode=${strictMode}: blocked Part B must not create/map staging`);
      assert.equal(probe.stagingUnmapped, 0);
      assert.equal(probe.live.size, 0, `strictMode=${strictMode}: blocked Part B settles all buffers`);
      assert.equal(probe.discarded.length, 0, `strictMode=${strictMode}: unsubmitted blocked Part B releases cleanly`);
    } finally {
      configurePerfGuards({ allowGPUReadback: true, strictMode: false });
    }
  }

  // Part B sentinel 0xffffffff and OOB >= vocabSize throw and release pooled staging cleanly.
  for (const badId of [0xffffffff, 16, 999]) {
    resetProbe({ argmaxTokenId: badId, vocabSize: 16 });
    await assert.rejects(
      executePartitionLayers(
        makeState(),
        { numTokens: 1, activationBytes: new ArrayBuffer(16), greedyArgmax: { padTokenId: null } },
        probe.controller.signal
      ),
      /No finite candidate logits/
    );
    assert.ok(probe.released.includes(probe.stagingBuffers[0]), `bad tokenId ${badId} releases staging`);
    assert.equal(probe.live.size, 0, `bad tokenId ${badId} cleans up`);
  }

  // Part B abort/failure cleanup settles pooled staging buffer and all pool buffers.
  for (const fail of ['argmax', 'submit', 'abort-after-submit', 'map']) {
    resetProbe({ fail });
    await assert.rejects(
      executePartitionLayers(
        makeState(),
        { numTokens: 1, activationBytes: new ArrayBuffer(16), greedyArgmax: { padTokenId: 0 } },
        probe.controller.signal
      ),
      fail === 'abort-after-submit' ? /abort/i : /failed/
    );
    if (fail === 'map') {
      assert.equal(probe.queueWaits, 1, 'Part B map failure waits for queue settlement before cleanup');
      assert.ok(probe.discarded.includes(probe.stagingBuffers[0]), 'Part B map failure discards pooled staging');
    } else if (fail !== 'argmax') {
      assert.ok(probe.released.includes(probe.stagingBuffers[0]), `Part B ${fail} settles 4B pooled staging`);
    }
    assert.equal(probe.live.size, 0, `Part B ${fail} settles every buffer`);
  }

  // 4. Resident ordered stage session: returnLogits: false eligibility, fallback guards, and suppressTokenIds parity.
  const dimensions = { modelId: 'partition-recorded-ordered', numLayers: 4, hiddenSize: 4, vocabSize: 4 };
  const plan = createOrderedLayerPartitionPlan({ ...dimensions, splitLayers: [2], activationPrecision: 'f32' });
  const planId = hashLayerPartitionPlan(plan);
  const stages = plan.partitions.map(({ index }) => ({
    index,
    participantId: `peer-${index}`,
    transportId: `transport-${index}`,
    residentId: `resident-${index}`,
    executionId: `sha256:${'b'.repeat(64)}`,
  }));
  const limits = {
    maxAttempts: 20, maxConcurrentAttempts: 2, maxTokens: 4, maxPromptTokens: 4,
    maxActivationBytes: 128, maxOutputCharacters: 128, maxPreparationMs: 60000,
  };
  const makeStageSession = async (genOpts, padTokenId = 0) => {
    const generation = resolveGenerationOptions(genOpts);
    const allocation = resolveResidentPartitionAllocation(
      { modelId: dimensions.modelId, architecture: dimensions },
      `sha256:${'a'.repeat(64)}`,
      { model: { id: dimensions.modelId, identity: `sha256:${'a'.repeat(64)}` }, plan, planId, index: 1, participantId: 'peer-1', generation, limits }
    );
    const pipeline = { modelPartition: { plan, index: 1 }, gpuContext: null, modelConfig: {}, dopplerLoader: { gpuBuffers: [] } };
    const session = await createResidentPartitionSession(pipeline, allocation, {
      tokenize: () => [1, 2],
      getTokenContract: () => ({ padTokenId }),
      createIncrementalDecoder: () => createBundledIncrementalDecoder({
        tokenForId: id => `t${id}`, byteLevel: false, byteDecoder: new Map(), wordPiece: false,
        splitEveryCharacter: false, wordPiecePrefix: '##',
      }),
    }, async () => {});
    return { session, generation, generationDigest: hashPartitionGeneration(generation) };
  };
  const makeId = (attemptId) => ({
    schema: 'doppler.resident-partition-attempt/v2',
    modelId: dimensions.modelId,
    modelIdentity: `sha256:${'a'.repeat(64)}`,
    planId,
    threadId: `thread-${attemptId}`,
    attemptId,
    requesterId: 'req',
    placementGeneration: 0,
    stages,
  });
  const actFor = (step, tokenPosition, numTokens) => ({
    shape: [1, numTokens, 4],
    dtype: 'f32',
    seqOffset: tokenPosition,
    step,
    tensorData: new Float32Array(numTokens * 4),
  });
  const signal = new AbortController().signal;

  // 4a. returnLogits: false on greedy decode (temp=0 and temp=0.5/topK=1) uses 4B GPU argmax and returns empty logits.
  for (const [label, genOpts] of [
    ['temp=0', { maxTokens: 3, maxSeqLen: 8, temperature: 0, topK: 0, topP: 1, repetitionPenalty: 1, repetitionPenaltyWindow: 0, presencePenalty: 0, useChatTemplate: false }],
    ['temp=0.5 topK=1', { maxTokens: 3, maxSeqLen: 8, temperature: 0.5, topK: 1, topP: 1, seed: 42, repetitionPenalty: 1, repetitionPenaltyWindow: 0, presencePenalty: 0, useChatTemplate: false }],
  ]) {
    residentFixture = { calls: [], readBufferCalls: 0, logits: [12, 11, 10, 9], sampledTokenId: 2 };
    const { session, generation, generationDigest } = await makeStageSession(genOpts, 0);
    const id = makeId(label);
    // Step 0 (prefill): never uses GPU greedy argmax even if returnLogits: false.
    const r0 = await session.executeStage({
      identity: id, partitionIndex: 1, step: 0, tokenPosition: 0, inputTokenCount: 2,
      inputTokenIds: [1, 2], generation, generationDigest, maxTokens: 3, continuation: null,
      activation: actFor(0, 0, 2), returnLogits: false, signal,
    });
    assert.equal(residentFixture.calls[0].input.greedyArgmax, undefined, `${label}: step 0 stays on full logits`);
    assert.equal(r0.logits.length, 4);
    assert.equal(r0.tokenId, 1, 'step 0 pad=0 masked, picks token 1');
    // Step 1 (decode): returnLogits: false activates greedyArgmax and returns empty logits without readBuffer.
    const rbBefore = residentFixture.readBufferCalls;
    const r1 = await session.executeStage({
      identity: id, partitionIndex: 1, step: 1, tokenPosition: 2, inputTokenCount: 1,
      inputTokenIds: [r0.tokenId], generation, generationDigest, maxTokens: 3, continuation: r0.continuation,
      activation: actFor(1, 2, 1), returnLogits: false, signal,
    });
    assert.deepEqual(residentFixture.calls[1].input.greedyArgmax, { padTokenId: 0 }, `${label}: step 1 uses greedyArgmax`);
    assert.equal(residentFixture.readBufferCalls, rbBefore, `${label}: step 1 skips full readBuffer`);
    assert.equal(r1.logits.length, 0, `${label}: step 1 returns empty Float32Array`);
    assert.equal(r1.tokenId, 2);
    assert.equal(r1.metrics.logitsReadbackMs, 0.15);
    await session.close();
  }

  // 4b. Fallbacks: temperature>0 && topK!=1, repetitionPenalty!=1, presencePenalty!=0, suppressTokenIds non-empty, default returnLogits.
  for (const [label, genOpts, returnLogits, expectedStep1Token] of [
    ['default returnLogits', { maxTokens: 3, maxSeqLen: 8, temperature: 0, topK: 1, topP: 1, repetitionPenalty: 1, repetitionPenaltyWindow: 0, presencePenalty: 0, useChatTemplate: false }, undefined, 1],
    ['stochastic temp>0 topK>1', { maxTokens: 3, maxSeqLen: 8, temperature: 0.8, topK: 4, topP: 1, seed: 7, repetitionPenalty: 1, repetitionPenaltyWindow: 0, presencePenalty: 0, useChatTemplate: false }, false, null],
    ['repetitionPenalty!=1', { maxTokens: 3, maxSeqLen: 8, temperature: 0, topK: 1, topP: 1, repetitionPenalty: 1.2, repetitionPenaltyWindow: 4, presencePenalty: 0, useChatTemplate: false }, false, null],
    ['presencePenalty!=0', { maxTokens: 3, maxSeqLen: 8, temperature: 0, topK: 1, topP: 1, repetitionPenalty: 1, repetitionPenaltyWindow: 4, presencePenalty: 0.5, useChatTemplate: false }, false, null],
    ['suppressTokenIds temp=0', { maxTokens: 3, maxSeqLen: 8, temperature: 0, topK: 0, topP: 1, repetitionPenalty: 1, repetitionPenaltyWindow: 0, presencePenalty: 0, suppressTokenIds: [1], useChatTemplate: false }, false, 2],
    ['suppressTokenIds temp=0.5 topK=1', { maxTokens: 3, maxSeqLen: 8, temperature: 0.5, topK: 1, topP: 1, seed: 1, repetitionPenalty: 1, repetitionPenaltyWindow: 0, presencePenalty: 0, suppressTokenIds: [1], useChatTemplate: false }, false, 2],
  ]) {
    residentFixture = { calls: [], readBufferCalls: 0, logits: [12, 11, 10, 10], sampledTokenId: 3 };
    const { session, generation, generationDigest } = await makeStageSession(genOpts, 0);
    const id = makeId(`fb-${label}`);
    const r0 = await session.executeStage({
      identity: id, partitionIndex: 1, step: 0, tokenPosition: 0, inputTokenCount: 2,
      inputTokenIds: [1, 2], generation, generationDigest, maxTokens: 3, continuation: null,
      activation: actFor(0, 0, 2), ...(returnLogits === undefined ? {} : { returnLogits }), signal,
    });
    const r1 = await session.executeStage({
      identity: id, partitionIndex: 1, step: 1, tokenPosition: 2, inputTokenCount: 1,
      inputTokenIds: [r0.tokenId], generation, generationDigest, maxTokens: 3, continuation: r0.continuation,
      activation: actFor(1, 2, 1), ...(returnLogits === undefined ? {} : { returnLogits }), signal,
    });
    assert.equal(residentFixture.calls[1].input.greedyArgmax, undefined, `${label}: must fall back to full logits`);
    assert.equal(r1.logits.length, 4, `${label}: returns full logits on fallback`);
    if (expectedStep1Token !== null) assert.equal(r1.tokenId, expectedStep1Token, `${label}: exact CPU sampling token`);
    await session.close();
  }

  // 4c. Invalid non-boolean returnLogits rejected.
  {
    const { session, generation, generationDigest } = await makeStageSession({
      maxTokens: 2, maxSeqLen: 8, temperature: 0, topK: 1, topP: 1, repetitionPenalty: 1, repetitionPenaltyWindow: 0, useChatTemplate: false,
    });
    await assert.rejects(
      session.executeStage({
        identity: makeId('bad-flag'), partitionIndex: 1, step: 0, tokenPosition: 0, inputTokenCount: 2,
        inputTokenIds: [1, 2], generation, generationDigest, maxTokens: 2, continuation: null,
        activation: actFor(0, 0, 2), returnLogits: 'no', signal,
      }),
      /returnLogits must be a boolean/
    );
    await session.close();
  }

  console.log('partition-recorded-logits-argmax.test: ok');
} finally {
  hooks.deregister();
  if (prevGPUBufferUsage === undefined) delete globalThis.GPUBufferUsage;
  else globalThis.GPUBufferUsage = prevGPUBufferUsage;
  if (prevGPUMapMode === undefined) delete globalThis.GPUMapMode;
  else globalThis.GPUMapMode = prevGPUMapMode;
  delete globalThis.partitionRecordedProbe;
  delete globalThis.partitionResidentProbe;
}
