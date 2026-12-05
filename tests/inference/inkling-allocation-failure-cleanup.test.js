// A buffer allocation that throws partway through a multi-buffer setup must
// not strand the buffers allocated before it. Each case injects one failure
// on a mock device (no GPU is opened) and counts what is left alive.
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

const { setDevice } = await import('../../src/gpu/device.js');
const { getBufferPool } = await import('../../src/memory/buffer-pool.js');
const { MixedGeometryKVCache } = await import('../../src/inference/kv-cache/mixed-geometry.js');
const { LoopSlotSession } = await import('../../src/inference/pipelines/text/loop/loop-session.js');
const { runInklingDepthMixer, runInklingMessageGate, runInklingMoE } = await import('../../src/gpu/kernels/inkling-ops.js');

const INJECTED = 'injected allocation failure';
const created = [];
let failOnLabel = null;
let failOnEncoderLabel = null;
let activeAtFailure = null;

const device = {
  queue: {
    submit() {},
    writeBuffer() {},
    onSubmittedWorkDone() {
      return Promise.resolve();
    },
  },
  features: new Set(['shader-f16']),
  limits: {
    maxStorageBufferBindingSize: 1 << 28,
    maxBufferSize: 1 << 28,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupSizeY: 1,
    maxComputeWorkgroupSizeZ: 1,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupStorageSize: 16384,
    maxStorageBuffersPerShaderStage: 16,
    maxUniformBufferBindingSize: 65536,
    maxComputeWorkgroupsPerDimension: 65535,
  },
  createBindGroup() {
    return {};
  },
  createBuffer(descriptor) {
    const label = descriptor?.label ?? '';
    if (failOnLabel && label.includes(failOnLabel)) {
      activeAtFailure = active();
      throw new Error(INJECTED);
    }
    const buffer = {
      label,
      size: descriptor?.size ?? 0,
      usage: descriptor?.usage ?? 0,
      destroyed: false,
      destroy() {
        this.destroyed = true;
      },
    };
    created.push(buffer);
    return buffer;
  },
  createCommandEncoder(descriptor) {
    if (failOnEncoderLabel && descriptor?.label === failOnEncoderLabel) {
      throw new Error(INJECTED);
    }
    return {
      clearBuffer() {},
      copyBufferToBuffer() {},
      finish() {
        return {};
      },
    };
  },
};

setDevice(device, { platformConfig: null });

function begin({ label = null, encoder = null } = {}) {
  created.length = 0;
  failOnLabel = label;
  failOnEncoderLabel = encoder;
  activeAtFailure = null;
}

function alive() {
  return created.filter((buffer) => !buffer.destroyed).map((buffer) => buffer.label);
}

function active() {
  return getBufferPool().getStats().activeBuffers;
}

const kvConfig = {
  useGPU: true,
  numLayers: 4,
  numHeads: 1,
  headDim: 8,
  maxSeqLen: 32,
  pageSize: 16,
  kvDtype: 'f32',
  slidingWindow: 8,
  slidingLayerLayout: 'ring',
  layerTypes: ['sliding_attention', 'sliding_attention', 'sliding_attention', 'full_attention'],
};

// 1. KV cache startup: the values buffer of slot 2 fails after its keys buffer exists.
begin({ label: 'mixed_kv_values_layer_2' });
assert.throws(() => new MixedGeometryKVCache(kvConfig), new RegExp(INJECTED));
assert.ok(created.some((buffer) => buffer.label === 'mixed_kv_keys_layer_2'), 'slot 2 keys were allocated');
assert.deepEqual(alive(), [], 'KV startup leaves no buffer alive');

// 2. Ring snapshot: the values backup of slot 1 fails after its keys backup exists.
begin();
const cache = new MixedGeometryKVCache(kvConfig);
const liveBefore = alive().length;
failOnLabel = 'mixed_kv_ring_snap_v_1';
await assert.rejects(() => cache.captureRingSnapshot(), new RegExp(INJECTED));
assert.ok(created.some((buffer) => buffer.label === 'mixed_kv_ring_snap_k_1'), 'slot 1 keys backup was allocated');
assert.deepEqual(alive().filter((label) => label.includes('ring_snap')), [], 'snapshot leaves no backup alive');
assert.equal(alive().length, liveBefore, 'the cache itself is untouched');
failOnLabel = null;
const snapshot = await cache.captureRingSnapshot();
assert.equal(snapshot.ringEntries.length, 3, 'a later snapshot still captures every ring slot');
assert.ok(snapshot.ringEntries.every((entry) => entry.keysGPU && entry.valuesGPU));
cache.releaseRingSnapshot(snapshot);

// 3. Loop session startup: the first reset fails after all four history buffers exist.
begin({ encoder: 'loop_conv_history_reset' });
assert.throws(
  () => new LoopSlotSession({ convKernelSize: 4, kvWidth: 8, hiddenSize: 16, stateSlotCount: 2 }),
  new RegExp(INJECTED)
);
assert.equal(created.length, 4, 'all four history buffers were allocated');
assert.deepEqual(alive(), [], 'loop session startup leaves no buffer alive');

// 4 to 6. Kernel scratch buffers: a later acquire fails; the pool must end with nothing active.
// The pool reuses released buffers, so these cases count active pool entries, not labels.
const input = { size: 64 };
const baseline = active();

begin({ label: 'inkling_depth_out' });
await assert.rejects(
  () => runInklingDepthMixer(null, [input, input], input, { numTokens: 1, hiddenSize: 8 }),
  new RegExp(INJECTED)
);
assert.equal(activeAtFailure, baseline + 1, 'the stacked input was held when the failure hit');
assert.equal(active(), baseline, 'depth mixer leaves no scratch buffer active');

begin({ label: 'inkling_mg_out' });
await assert.rejects(
  () => runInklingMessageGate(null, input, input, {}, { numTokens: 1, hiddenSize: 8, gateRank: 2 }),
  new RegExp(INJECTED)
);
assert.equal(activeAtFailure, baseline + 1, 'the concat buffer was held when the failure hit');
assert.equal(active(), baseline, 'message gate leaves no scratch buffer active');

begin({ label: 'inkling_moe_act' });
await assert.rejects(
  () => runInklingMoE(null, input, {}, {
    numTokens: 1, hiddenSize: 8, intermediateSize: 16, numExperts: 4, topK: 2,
  }),
  new RegExp(INJECTED)
);
assert.equal(activeAtFailure, baseline + 3, 'three scratch buffers were held when the failure hit');
assert.equal(active(), baseline, 'MoE leaves no scratch buffer active');

console.log('inkling-allocation-failure-cleanup.test: ok');
