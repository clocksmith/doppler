import assert from 'node:assert/strict';
import { bootstrapNodeWebGPU } from '../../src/tooling/node-webgpu.js';
import { initDevice, getDevice } from '../../src/gpu/device.js';
import { createKVCache } from '../../src/inference/pipelines/text/initialization/init-kv-cache.js';
import { MixedGeometryKVCache } from '../../src/inference/kv-cache/mixed-geometry.js';
import { compileExecutionSchedule } from '../../src/config/schema/execution/execution-schedule.schema.js';
import { createLoopSlotSession } from '../../src/inference/pipelines/text/loop/loop-session.js';
import {
  withLoopSequenceTransaction,
  assertLoopSessionUsable,
} from '../../src/inference/pipelines/text/loop/loop-transaction.js';

const boot = await bootstrapNodeWebGPU();
assert.equal(boot.ok, true, `Physical WebGPU required: ${boot.detail ?? 'unavailable'}`);
await initDevice();
const device = getDevice();
assert.ok(device, 'WebGPU device must initialize');

const miniRawLayerTypes = Array.from({ length: 24 }, (_, idx) => (
  idx % 6 === 5 ? 'full_attention' : 'hybrid_sliding'
));

const miniSchedule = compileExecutionSchedule({
  kind: 'fixed-loop',
  weightLayers: 24,
  executionLayers: 48,
  coreStart: 6,
  coreEnd: 18,
  passes: 3,
  blockSize: 6,
  gateRank: 64,
  expectedSlotCounts: {
    sliding: 40,
    full: 8,
  },
}, {
  numLayers: 24,
  layerTypes: miniRawLayerTypes,
  slidingWindow: 1024,
});

// 1. Pre-load 8K / 1024-ring geometry & 416 MiB exact memory assertion.
const miniModelConfig = {
  numLayers: 24,
  hiddenSize: 2304,
  numHeads: 24,
  numKVHeads: 8,
  headDim: 128,
  maxSeqLen: 8192,
  slidingWindow: 1024,
  layerTypes: miniRawLayerTypes,
  executionSchedule: miniSchedule,
  loopArchitecture: { sconvKernelSize: 4 },
};
const miniRuntimeKV = {
  layout: 'contiguous',
  kvDtype: 'f16',
  maxSeqLen: 8192,
  pageSize: 256,
  tiering: { mode: 'off', compression: { mode: 'none' }, gating: { mode: 'force-off' } },
  quantization: { mode: 'none' },
};

const kv8k = createKVCache(miniModelConfig, true, false, miniRuntimeKV);
assert.ok(kv8k instanceof MixedGeometryKVCache, 'Fixed-loop schedule must select MixedGeometryKVCache');
const summary8k = kv8k.getSlotGeometrySummary();
assert.equal(summary8k.totalSlots, 48);
assert.equal(summary8k.ringSlots, 40);
assert.equal(summary8k.contiguousSlots, 8);
const EXPECTED_416_MIB = (40 * 1024 + 8 * 8192) * 8 * 128 * 2 * 2;
assert.equal(EXPECTED_416_MIB, 416 * 1024 * 1024);
assert.equal(summary8k.totalBytes, EXPECTED_416_MIB);
kv8k.destroy();

// 2. Ring write + injected dispatch failure -> exact rollback AND poison/refuse-reuse proof.
async function readF32(buffer, byteLength = buffer.size) {
  const staging = device.createBuffer({
    size: byteLength,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buffer, 0, staging, 0, byteLength);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const copy = new Float32Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  return copy;
}

function makeUploadBuf(values) {
  const buf = device.createBuffer({
    size: values.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buf, 0, values);
  return buf;
}

const tinySchedule = compileExecutionSchedule({
  kind: 'fixed-loop',
  weightLayers: 24,
  executionLayers: 48,
  coreStart: 6,
  coreEnd: 18,
  passes: 3,
  blockSize: 6,
  gateRank: 8,
  expectedSlotCounts: { sliding: 40, full: 8 },
}, {
  numLayers: 24,
  layerTypes: miniRawLayerTypes,
  slidingWindow: 4,
});

const tinyModelConfig = {
  numLayers: 24,
  hiddenSize: 16,
  numHeads: 4,
  numKVHeads: 2,
  headDim: 4,
  maxSeqLen: 16,
  slidingWindow: 4,
  layerTypes: miniRawLayerTypes,
  executionSchedule: tinySchedule,
  loopArchitecture: { sconvKernelSize: 4 },
};
const tinyRuntimeKV = {
  layout: 'contiguous',
  kvDtype: 'f32',
  maxSeqLen: 16,
  pageSize: 4,
  tiering: { mode: 'off', compression: { mode: 'none' }, gating: { mode: 'force-off' } },
  quantization: { mode: 'none' },
};

const kvTiny = createKVCache(tinyModelConfig, true, false, tinyRuntimeKV);
const loopSession = createLoopSlotSession(tinyModelConfig);
assert.ok(loopSession);

const kvWidth = tinyModelConfig.numKVHeads * tinyModelConfig.headDim; // 8 floats
// Fill ring slot 0 with 4 tokens (filling the entire 4-token ring).
const initialK = new Float32Array(4 * kvWidth).map((_, i) => i + 1);
const initialV = new Float32Array(4 * kvWidth).map((_, i) => (i + 1) * 10);
const initKBuf = makeUploadBuf(initialK);
const initVBuf = makeUploadBuf(initialV);
kvTiny.updateFromGPU(0, initKBuf, initVBuf, 0, 4);
const initialConv = new Float32Array(loopSession.strides.kConv).map((_, i) => 100 + i);
device.queue.writeBuffer(loopSession.getBuffer('kConv'), 0, initialConv);
await device.queue.onSubmittedWorkDone();

const pipelineState = {
  modelConfig: tinyModelConfig,
  kvCache: kvTiny,
  loopSession,
  loopSequenceCorrupted: false,
  isLoaded: true,
  currentSeqLen: 4,
  decodeStepCount: 0,
};

// Overwrite ring position 4 % 4 == 0 and conv slot 0, then inject a dispatch failure!
const overwriteK = new Float32Array(kvWidth).fill(999);
const overwriteV = new Float32Array(kvWidth).fill(-999);
const overwriteKBuf = makeUploadBuf(overwriteK);
const overwriteVBuf = makeUploadBuf(overwriteV);
const overwriteConv = new Float32Array(loopSession.strides.kConv).fill(777);

// Case A, in both rollback modes: the one-token step at position 4 declares its token count.
for (const mode of ['full', 'delta']) {
  await assert.rejects(
    withLoopSequenceTransaction(pipelineState, { _loopRollbackMode: mode }, async () => {
      kvTiny.updateFromGPU(0, overwriteKBuf, overwriteVBuf, 4, 1);
      device.queue.writeBuffer(loopSession.getBuffer('kConv'), 0, overwriteConv);
      pipelineState.currentSeqLen = 5;
      await device.queue.onSubmittedWorkDone();
      throw new Error('Injected GPU dispatch failure after ring write');
    }, { tokens: 1 }),
    /Injected GPU dispatch failure after ring write/
  );

  // Verify ring KV slot 0 AND packed conv history were restored byte-for-byte!
  const restoredK = await readF32(kvTiny.getKeyCache(0));
  const restoredV = await readF32(kvTiny.getValueCache(0));
  const restoredConv = await readF32(loopSession.getBuffer('kConv'), initialConv.byteLength);
  assert.deepEqual(Array.from(restoredK), Array.from(initialK), `${mode}: keys restored`);
  assert.deepEqual(Array.from(restoredV), Array.from(initialV), `${mode}: values restored`);
  assert.deepEqual(Array.from(restoredConv), Array.from(initialConv), `${mode}: conv restored`);
  assert.equal(pipelineState.currentSeqLen, 4);
  assert.equal(pipelineState.loopSequenceCorrupted, false);
  assert.equal(pipelineState.isLoaded, true);
  assertLoopSessionUsable(pipelineState);
}

// Case A2: Verify copyKVCacheState copies MixedGeometryKVCache ring + full slots atomically.
const { copyKVCacheState } = await import('../../src/inference/kv-cache/copy-state.js');
const kvClone = createKVCache(tinyModelConfig, true, false, tinyRuntimeKV);
await copyKVCacheState(kvClone, kvTiny);
assert.equal(kvClone.currentSeqLen, kvTiny.currentSeqLen);
assert.equal(kvClone.totalTokensSeen, kvTiny.totalTokensSeen);
assert.deepEqual(Array.from(await readF32(kvClone.getKeyCache(0))), Array.from(initialK));
assert.deepEqual(Array.from(await readF32(kvClone.getValueCache(0))), Array.from(initialV));
kvClone.destroy();

// Case B: If rollback fails after a ring write, session MUST poison and refuse reuse!
await assert.rejects(
  withLoopSequenceTransaction(pipelineState, { _loopRollbackMode: 'full', _simulateLoopRollbackFailure: true }, async () => {
    kvTiny.updateFromGPU(0, overwriteKBuf, overwriteVBuf, 4, 1);
    pipelineState.currentSeqLen = 5;
    throw new Error('Injected GPU dispatch failure with unrecoverable rollback');
  }),
  /session poisoned and refuses reuse/i
);
assert.equal(pipelineState.loopSequenceCorrupted, true);
assert.equal(pipelineState.isLoaded, false);
await assert.rejects(
  withLoopSequenceTransaction(pipelineState, {}, async () => 'should-not-run'),
  /Refusing reuse of corrupted loop session/i
);

initKBuf.destroy();
initVBuf.destroy();
overwriteKBuf.destroy();
overwriteVBuf.destroy();
loopSession.destroy();
kvTiny.destroy();

console.log('loop-slot-state-physical.test: passed');
process.exit(0);
