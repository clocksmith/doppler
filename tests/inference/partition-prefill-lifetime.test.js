import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';
import { dispatch, beginImmediateDispatchProfile } from '../../src/gpu/kernels/dispatch.js';

// Inject GPU ports only: exercise real partition orchestration and configured
// chunk boundaries. This is lifetime evidence, not numerical GPU evidence.
const prevGPUMapMode = globalThis.GPUMapMode;
globalThis.GPUMapMode = prevGPUMapMode ?? { READ: 0x0001 };

const target = new URL("../../src/inference/pipelines/text/partitions/partition-execution.js", import.meta.url).href;
let probe;
let expectRecordedLayers = true;
globalThis.partitionLifetime = {
  acquire(size) {
    if (probe.live.size >= (probe.wire ? 8 : 7)) throw Error('allocation budget exceeded');
    const buffer = { size, bytes: new Uint8Array(size), __dopplerFakeGPUBuffer: true };
    probe.live.add(buffer); probe.peak = Math.max(probe.peak, probe.live.size); return buffer;
  },
  createStagingBuffer(size) {
    if (probe.live.size >= (probe.wire ? 8 : 7)) throw Error('allocation budget exceeded');
    const buffer = {
      size,
      bytes: new Uint8Array(size),
      __dopplerFakeGPUBuffer: true,
      mapped: false,
      async mapAsync(_mode, _offset = 0, _len = size) {
        if (probe.fail === 'cancel' || (probe.fail === 'later-cancel' && probe.submissions === 4)) probe.controller.abort();
        this.mapped = true;
      },
      getMappedRange(offset = 0, len = size) {
        return this.bytes.buffer.slice(offset, offset + len);
      },
      unmap() {
        assert.equal(this.mapped, true);
        this.mapped = false;
      },
    };
    probe.live.add(buffer);
    probe.peak = Math.max(probe.peak, probe.live.size);
    return buffer;
  },
  release(buffer) { assert(probe.live.delete(buffer), 'owned buffer released exactly once'); },
  recorder() {
    if (probe.fail === 'recorder' && probe.submissions > 0) throw Error('recorder failed');
    const owned = new Set(); let deferredOwned = null; let submitted = false; let dispatches = 0;
    return {
      device: probe.device ??= { queue: { async onSubmittedWorkDone() {
        probe.queueBarriers = (probe.queueBarriers ?? 0) + 1;
        if (probe.fail === 'queue' || probe.fail === 'logits-cancel-queue') throw Error('queue failed');
      } } },
      trackTemporaryBuffer(buffer) { assert(!submitted); owned.add(buffer); },
      isProfilingEnabled: () => probe.fail !== 'timestamp',
      recordDispatch() { dispatches++; },
      submitPartial() { probe.kernelSubmissions = (probe.kernelSubmissions ?? 0) + 1; },
      getStats: () => ({ submitted, dispatches: [] }),
      getEncoder: () => ({ copyBufferToBuffer(source, sourceOffset, destination, destinationOffset, size) {
        if (probe.fail === 'copy') throw Error('copy failed');
        destination.bytes.set(source.bytes.subarray(sourceOffset, sourceOffset + size), destinationOffset);
      } }),
      submit(options = {}) {
        submitted = true; probe.submissions++;
        const cleanup = options.cleanup ?? 'queue';
        if (probe.fail === 'submit') {
          for (const buffer of owned) globalThis.partitionLifetime.release(buffer);
          owned.clear();
          throw Error('submit failed');
        }
        if (cleanup === 'deferred') {
          deferredOwned = [...owned];
          owned.clear();
          return;
        }
        for (const buffer of owned) globalThis.partitionLifetime.release(buffer);
        owned.clear();
      },
      async completeDeferredCleanup(options = {}) {
        const discardPooled = options.discardPooled === true;
        if (deferredOwned) {
          const list = deferredOwned;
          deferredOwned = null;
          for (const buffer of list) {
            if (discardPooled) {
              globalThis.partitionLifetime.release(buffer);
              (globalThis.partitionLifetime.discarded ??= []).push(buffer);
            } else {
              globalThis.partitionLifetime.release(buffer);
            }
          }
        }
      },
      async submitAndWait() {
        submitted = true; probe.submissions++;
        for (const buffer of owned) globalThis.partitionLifetime.release(buffer);
        owned.clear();
        if (probe.fail === 'submit') throw Error('submit failed');
        if (probe.fail === 'cancel' || (probe.fail === 'later-cancel' && probe.submissions === 4)) probe.controller.abort();
      },
      resolveProfileTimings: async options => options?.requireComplete ? { paired: dispatches * 2 } : null,
      async abort() { for (const buffer of owned) globalThis.partitionLifetime.release(buffer); owned.clear(); },
    };
  },
  layer(layer, previous, tokens, prefill, context) {
    assert(probe.live.has(previous), 'carried activation remains owned');
    assert.equal(Boolean(context.recorder), expectRecordedLayers, 'resident layers honor ordinary prefill batching policy');
    if (probe.profile) dispatch(probe.device, { label: 'paired' }, {}, 1, 'paired');
    if (layer === 0 && probe.chunks) probe.chunks.push({ tokens, prefill, position: context.currentSeqLen });
    if (probe.fail === 'layer' && layer === 4) throw Error('layer failed');
    if (probe.fail === 'later-layer' && context.currentSeqLen === 3 && layer === 4) throw Error('later-layer failed');
    if (context.state.linearAttentionRuntime) {
      const prefix = context.state.linearAttentionRuntime.layers.get(layer);
      assert.equal(prefix?.seqLen ?? 0, context.currentSeqLen, 'each chunk extends the existing recurrent prefix');
      context.state.linearAttentionRuntime.layers.set(layer, { seqLen: context.currentSeqLen + tokens });
    }
    const output = globalThis.partitionLifetime.acquire(previous.size);
    output.bytes.set(previous.bytes);
    context.recorder?.trackTemporaryBuffer(output);
    return output;
  },
};
globalThis.partitionLifetime.getDevice = () => probe.wire ? { features: new Set(['shader-f16']), queue: { writeBuffer(buffer, _offset, bytes) { buffer.bytes.set(bytes); } } } : undefined;
globalThis.partitionLifetime.castInput = async (_recorder, input) => {
  const out = globalThis.partitionLifetime.acquire(input.shape.reduce((a, b) => a * b, 1) * 4);
  const target = new Float32Array(out.bytes.buffer);
  const source = new Uint16Array(input.buffer.bytes.buffer);
  target.set(Array.from(source, float16ToFloat32));
  return { buffer: out };
};
globalThis.partitionLifetime.castOutput = async buffer => {
  if (probe.fail === 'wire') throw Error('wire failed');
  return Uint16Array.from(new Float32Array(buffer.bytes.buffer), float32ToFloat16).buffer;
};
globalThis.partitionLifetime.recordCastOutput = async (recorder, input, shape) => {
  if (probe.fail === 'wire') throw Error('wire failed');
  const size = shape.reduce((a, b) => a * b, 1);
  const byteLength = size * 2;
  const guardOffset = Math.ceil(byteLength / 4) * 4;
  const readbackSize = guardOffset + 16;
  const staging = globalThis.partitionLifetime.createStagingBuffer(readbackSize);
  recorder.trackTemporaryBuffer(staging);
  const encoded = Uint16Array.from(new Float32Array(input.bytes.buffer, 0, size), float32ToFloat16);
  staging.bytes.set(new Uint8Array(encoded.buffer, encoded.byteOffset, encoded.byteLength), 0);
  return { staging, byteLength, guardOffset, readbackSize };
};
globalThis.partitionLifetime.decodeCastOutput = (bytes, byteLength, guardOffset) => {
  if (new DataView(bytes).getUint32(guardOffset, true) !== 0) {
    throw Error('Partition f16 transport rejected nonfinite or overflowing activations.');
  }
  return bytes.slice(0, byteLength);
};
const modules = {
  "../../../../gpu/device.js": 'export const getDevice = () => partitionLifetime.getDevice();',
  "../../../../gpu/kernels/cast.js": `export const recordCastF16ToF32 = (...args) => partitionLifetime.castInput(...args);
    export const castF16ToF32 = input => partitionLifetime.castInput(null, input);`,
  './partition-wire.js': `export const readPartitionF16Boundary = (...args) => partitionLifetime.castOutput(...args);
    export const recordPartitionF16BoundaryReadback = (...args) => partitionLifetime.recordCastOutput(...args);
    export const decodePartitionF16BoundaryBytes = (...args) => partitionLifetime.decodeCastOutput(...args);`,
  "../../../../gpu/command-recorder.js": 'export const createCommandRecorder = () => partitionLifetime.recorder();',
  "../../../../memory/buffer-pool.js": `export const acquireBuffer = size => partitionLifetime.acquire(size);
    export const createStagingBuffer = size => partitionLifetime.createStagingBuffer(size);
    export const releaseBuffer = buffer => partitionLifetime.release(buffer);
    export const discardBuffer = buffer => { partitionLifetime.release(buffer); (partitionLifetime.discarded ??= []).push(buffer); };
    export const uploadData = (buffer, source) => buffer.bytes.set(ArrayBuffer.isView(source)
      ? new Uint8Array(source.buffer, source.byteOffset, source.byteLength) : new Uint8Array(source));
    export const readBuffer = async (buffer, size) => buffer.bytes.slice(0, size).buffer;`,
  '../execution/layer.js': 'export const processLayer = (...args) => partitionLifetime.layer(...args);',
  "../generator/session/session-context.js": 'export const buildLayerContext = (state, recorder) => ({ state, recorder, currentSeqLen: state.currentSeqLen });',
  '../execution/layer-partition-contract.js': `export { validateActivationTensorShape, getPartitionActivationContract } from '${new URL("../../src/inference/pipelines/text/execution/layer-partition-contract.js", import.meta.url).href}';
    export const resolveLayerPartition = () => ({layerRange: [0, 11], hasEmbedding: false, hasLmHead: partitionLifetime.hasLmHead()});`,
  "../logits/logits-config.js": `export const getLogitsWeights = () => ({});
    export const getLogitsConfig = (_state, phase) => {
      if (!['prefill', 'decode'].includes(phase)) throw Error('Missing stage logits phase');
      return {executionPhase: phase};
    };`,
  "../logits/index.js": 'export const computeLogits = (...args) => partitionLifetime.logits(...args);',
};
globalThis.partitionLifetime.hasLmHead = () => probe.hasLmHead === true;
globalThis.partitionLifetime.logits = (_output, tokens) => {
  probe.logitsCalls.push(tokens);
  if (probe.fail === 'logits-cancel-queue') probe.controller.abort();
  return { logitsBuffer: globalThis.partitionLifetime.acquire(16), vocabSize: 4 };
};
const hooks = registerHooks({ resolve(specifier, context, next) {
  if (context.parentURL === target && modules[specifier]) return { url: `data:text/javascript,${encodeURIComponent(modules[specifier])}`, shortCircuit: true };
  return next(specifier, context);
} });
try {
  const { executePartitionLayers } = await import(target);
  const state = { useGPU: true, manifest: {}, modelPartition: { plan: { activationDtype: 'f32' } },
    modelConfig: { hiddenSize: 4, useMoE: false, numKvSharedLayers: 0, hiddenSizePerLayerInput: null,
      decodeStrategy: 'incremental', causalAttention: true }, currentSeqLen: 0, kvCache: { maxSeqLen: 16 },
    executionPlanState: { primaryPlan: { activationDtype: 'f32', finitenessGuardEnabled: false, defaultDisableCommandBatching: false } },
    resolvedRuntimeSession: { runtime: { session: { intermediatePrecision: 'f32' } } },
    runtimeConfig: { shared: { debug: { profiler: { enabled: false } } },
      inference: { session: { usePostFfnNextInputRMSNormPairFusion: false, prefillChunkLayers: 4, prefillTokenChunkSize: null } } } };
  for (const fail of [null, 'layer', 'submit', 'copy', 'recorder', 'cancel']) {
    probe = { live: new Set(), peak: 0, submissions: 0, fail, controller: new AbortController() };
    const operation = executePartitionLayers(state, { numTokens: 2, activationBytes: new ArrayBuffer(32) }, probe.controller.signal);
    if (fail) await assert.rejects(operation, fail === 'cancel' ? /abort/i : new RegExp(`${fail} failed`));
    else {
      assert.equal((await operation).activationBytes.byteLength, 32);
      assert.equal(probe.submissions, 3);
      assert(probe.peak <= 7);
    }
    assert.equal(probe.live.size, 0, `${fail || 'success'} settles all owned buffers`);
  }
  // The declared immediate-execution policy also applies when the prompt fits
  // one token chunk. It must reach both the stage kernels and their cleanup.
  state.runtimeConfig.inference.session.prefillTokenChunkSize = 256;
  state.executionPlanState.primaryPlan.defaultDisableCommandBatching = true;
  expectRecordedLayers = false;
  state.runtimeConfig.shared.debug.profiler.enabled = true;
  for (const fail of [null, 'layer', 'timestamp']) {
    probe = { live: new Set(), peak: 0, submissions: 0, fail, profile: true, controller: new AbortController() };
    const operation = executePartitionLayers(state, { numTokens: 2, activationBytes: new ArrayBuffer(32) }, probe.controller.signal);
    if (fail) await assert.rejects(operation, fail === 'timestamp' ? /timestamp/ : /layer failed/);
    else {
      const result = await operation;
      assert.equal(result.timing.gpuKernelsMs, 24, 'immediate timing aggregates all12 kernels');
      assert.equal(probe.kernelSubmissions, 12);
      assert.equal(probe.submissions, 3, 'existing layer boundaries preserved');
    }
    assert.equal(probe.live.size, 0);
    const release = beginImmediateDispatchProfile(probe.device, () => ({ device: probe.device, isProfilingEnabled: () => true }));
    release();
  }
  state.runtimeConfig.shared.debug.profiler.enabled = false;
  for (const fail of [null, 'layer', 'submit', 'copy', 'recorder', 'cancel', 'queue']) {
    probe = { live: new Set(), peak: 0, submissions: 0, fail, controller: new AbortController() };
    const operation = executePartitionLayers(state, { numTokens: 2, activationBytes: new ArrayBuffer(32) }, probe.controller.signal);
    if (fail) await assert.rejects(operation, fail === 'cancel' ? /abort/i
      : fail === 'queue' ? /confirm submitted-work/ : new RegExp(`${fail} failed`));
    else assert.equal((await operation).activationBytes.byteLength, 32);
    assert.equal(probe.queueBarriers, 1, 'direct submissions settle independently of carry recorder ownership');
    assert.equal(probe.live.size, 0, `${fail || 'success'} direct execution transfers every owner`);
    if (fail === 'queue') assert(globalThis.partitionLifetime.discarded.length > 0, 'unknown completion transfers buffers to quarantine, never reuse');
  }
  probe = { live: new Set(), peak: 0, submissions: 0, fail: 'logits-cancel-queue',
    controller: new AbortController(), hasLmHead: true, logitsCalls: [] };
  const discardedBefore = globalThis.partitionLifetime.discarded.length;
  await assert.rejects(executePartitionLayers(state, { numTokens: 2, activationBytes: new ArrayBuffer(32) },
    probe.controller.signal), error => error instanceof AggregateError
      && /abort/i.test(error.errors[0].message) && /queue failed/.test(error.errors[1].message));
  assert.equal(globalThis.partitionLifetime.discarded.length - discardedBefore, 2,
    'unsettled logits and boundary output are quarantined after cancellation');
  assert.equal(probe.live.size, 0);
  state.runtimeConfig.inference.session.prefillTokenChunkSize = 3;
  state.modelConfig.layerTypes = Array(12).fill('linear_attention');
  const storage = Uint8Array.from({ length: 144 }, (_, index) => index);
  const input = { numTokens: 8, activationBytes: storage.subarray(8, 136) };
  for (const fail of [null, 'later-layer', 'later-cancel']) {
    for (const hasLmHead of [false, true]) {
      state.linearAttentionRuntime = { layers: new Map() };
      probe = { live: new Set(), peak: 0, submissions: 0, fail, controller: new AbortController(),
        chunks: [], logitsCalls: [], hasLmHead };
      const operation = executePartitionLayers(state, input, probe.controller.signal);
      if (fail) await assert.rejects(operation, fail === 'later-cancel' ? /abort/i : /later-layer failed/);
      else {
        const result = await operation;
        assert.deepEqual(probe.chunks, [
          { tokens: 3, prefill: true, position: 0 },
          { tokens: 3, prefill: true, position: 3 },
          { tokens: 2, prefill: true, position: 6 },
        ]);
        assert.equal(probe.submissions, 9, 'layer submissions remain bounded inside every token chunk');
        assert.deepEqual([...state.linearAttentionRuntime.layers.values()].map(value => value.seqLen), Array(12).fill(8));
        if (hasLmHead) {
          assert.deepEqual(probe.logitsCalls, [2], 'only the final token chunk computes logits');
          globalThis.partitionLifetime.release(result.logits.logitsBuffer);
        } else assert.deepEqual(new Uint8Array(result.activationBytes), input.activationBytes, 'byte assembly preserves row order and source view offsets');
      }
      assert.equal(state.currentSeqLen, 0, 'the resident operation owns the full-prompt sequence advance');
      assert.equal(probe.live.size, 0, `${fail || 'success'} token chunks settle every buffer`);
      assert(probe.peak <= 7);
    }
  }
  state.linearAttentionRuntime = { layers: new Map() };
  for (const badInput of [{ numTokens: 8, activationBytes: new ArrayBuffer(16) },
    { numTokens: 17, activationBytes: new ArrayBuffer(272) }]) {
    probe = { live: new Set(), peak: 0, submissions: 0, controller: new AbortController() };
    await assert.rejects(executePartitionLayers(state, badInput, probe.controller.signal), /byte length|sequence allocation/);
    assert.equal(probe.submissions, 0);
    assert.equal(probe.live.size, 0);
  }

  state.modelPartition.plan = { activationDtype: 'f32', activationPrecision: 'two-f32', activationComponents: 2, activationElementStrideBytes: 8 };
  state.resolvedRuntimeSession.runtime.session.intermediatePrecision = 'two-f32';
  probe = { live: new Set(), peak: 0, submissions: 0, controller: new AbortController() };
  await assert.rejects(executePartitionLayers(state, { numTokens: 2, activationBytes: new ArrayBuffer(64) }, probe.controller.signal), /bound paired kernel/);
  assert.equal(probe.live.size, 0);
  Object.assign(state.executionPlanState.primaryPlan, { activationPrecision: 'two-f32', activationComponents: 2, activationElementStrideBytes: 8 });
  const pairedBytes = Uint8Array.from({length: 272}, (_, i) => i % 256).subarray(8,264);
  for (const fail of [null, 'later-cancel', 'later-layer']) {
    state.linearAttentionRuntime = { layers: new Map() };
    probe = { live: new Set(), peak: 0, submissions: 0, fail, controller: new AbortController(), chunks: [] };
    const operation = executePartitionLayers(state, { numTokens: 8, activationBytes: pairedBytes }, probe.controller.signal);
    if (fail) await assert.rejects(operation, fail === 'later-cancel' ? /abort/i : /later-layer failed/);
    else assert.deepEqual(new Uint8Array((await operation).activationBytes), pairedBytes, 'paired words and row offsets survive chunk/carry/readback');
    assert.equal(probe.live.size, 0, 'paired intermediate owners settle');
  }
  state.linearAttentionRuntime = { layers: new Map() };
  state.resolvedRuntimeSession.runtime.session.intermediatePrecision = 'f32';
  probe = { live: new Set(), peak: 0, submissions: 0, controller: new AbortController() };
  await assert.rejects(executePartitionLayers(state, { numTokens: 8, activationBytes: pairedBytes }, probe.controller.signal), /precision.*match/);
  assert.equal(probe.live.size, 0); assert.equal(probe.submissions, 0);

  // Explicit wire f16 is expanded on GPU before f32 layers; chunks use wire
  // row bytes while layer carries use execution row bytes. GPU ports are injected.
  state.modelPartition.plan = { activationDtype: 'f16', activationPrecision: 'f16',
    activationComponents: 1, activationElementStrideBytes: 2, executionPrecision: 'f32' };
  delete state.executionPlanState.primaryPlan.activationPrecision;
  delete state.executionPlanState.primaryPlan.activationComponents;
  delete state.executionPlanState.primaryPlan.activationElementStrideBytes;
  const wireInput = Uint16Array.from({ length: 34 }, (_, i) => float32ToFloat16(i / 8)).subarray(1, 33);
  for (const recorded of [true, false]) for (const fail of recorded ? [null, 'layer', 'cancel', 'wire'] : [null, 'later-layer', 'later-cancel', 'wire']) {
    state.runtimeConfig.inference.session.prefillTokenChunkSize = recorded ? null : 3;
    expectRecordedLayers = recorded;
    state.executionPlanState.primaryPlan.defaultDisableCommandBatching = !recorded;
    state.linearAttentionRuntime = { layers: new Map() };
    probe = { live: new Set(), peak: 0, submissions: 0, fail, wire: true,
      controller: new AbortController(), chunks: [] };
    const operation = executePartitionLayers(state, { numTokens: 8, activationBytes: wireInput }, probe.controller.signal);
    if (fail) await assert.rejects(operation, fail.includes('cancel') ? /abort/i : new RegExp(fail + ' failed'));
    else assert.deepEqual(new Uint16Array((await operation).activationBytes), wireInput, 'explicit f16 rows preserved around f32 execution');
    assert.equal(probe.live.size, 0, 'wire conversion success/failure settles every buffer');
  }
  for (const invalid of [0x7c00, 0xfc00, 0x7e00]) {
    state.linearAttentionRuntime = { layers: new Map() };
    probe = { live: new Set(), peak: 0, submissions: 0, wire: true, controller: new AbortController() };
    const bytes = new Uint16Array(4); bytes[2] = invalid;
    await assert.rejects(executePartitionLayers(state, { numTokens: 1, activationBytes: bytes }, probe.controller.signal), /nonfinite/);
    assert.equal(probe.live.size, 0); assert.equal(probe.submissions, 0);
  }
} finally {
  hooks.deregister();
  if (prevGPUMapMode === undefined) delete globalThis.GPUMapMode;
  else globalThis.GPUMapMode = prevGPUMapMode;
  delete globalThis.partitionLifetime;
}
console.log('partition-prefill-lifetime: bounded chunks, carry, failures and cancellation passed');
