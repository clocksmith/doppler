import assert from 'node:assert/strict';
import { setDevice } from '../../src/gpu/device.js';
import { validateSharedSlotGeometry, executeSharedSlotGateUp, executeSharedSlotDown } from '../../src/gpu/kernels/moe-shared-slot.js';
import { resolveQwenSharedSlot, resolveQwenSharedSlotVariants } from '../../src/inference/pipelines/text/ffn/qwen-shared-expert.js';

const geometry = { numTokens: 1, numExperts: 4, topK: 3, hiddenSize: 64, intermediateSize: 32, sharedSize: 96, swigluLimit: null };
validateSharedSlotGeometry(geometry);
for (const patch of [{ numTokens: 0 }, { topK: 5 }, { sharedSize: 33 }, { hiddenSize: 63 },
  { swigluLimit: undefined }, { swigluLimit: Infinity }]) {
  assert.throws(() => validateSharedSlotGeometry({ ...geometry, ...patch }));
}

const gu = { op: 'moe_shared_slot_gu', kernel: 'moe_shared_slot_gu_f32.wgsl', entry: 'main' };
const down = { op: 'moe_shared_slot_down', kernel: 'moe_shared_slot_down_f32.wgsl', entry: 'main' };
const kernelPath = { decode: { steps: [gu, down] }, prefill: { steps: [] }, layerOverrides: [
  { layers: [2], decode: { steps: [{ op: 'untouched' }] } },
] };
const lookup = { kernelPath, phase: 'decode', layerIdx: 0 };
assert.equal(resolveQwenSharedSlot(lookup), true);
assert.equal(resolveQwenSharedSlot({ ...lookup, phase: 'prefill' }), false);
assert.equal(resolveQwenSharedSlot({ ...lookup, layerIdx: 2 }), false);
for (const steps of [[gu], [down], [gu, gu, down], [gu, { ...down, kernel: 'residual.wgsl' }],
  [{ ...gu, constants: { TOP_K: 8 } }, down], [gu, down, { op: 'moe_shared_combine' }]]) {
  assert.throws(() => resolveQwenSharedSlot({ ...lookup, kernelPath: { decode: { steps } } }));
}
assert.throws(() => resolveQwenSharedSlot({ ...lookup, phase: undefined }));

// Fail before resource allocation when the device cannot hold the declared reduction.
const recorder = { device: { limits: { maxComputeInvocationsPerWorkgroup: 32, maxComputeWorkgroupStorageSize: 16384 } } };
await assert.rejects(executeSharedSlotGateUp(recorder, {}, {}, { ...geometry, variant: 'native_f32' }), /workgroup limits/);
// The kernel-path step names the variant; nothing defaults it.
await assert.rejects(executeSharedSlotGateUp(recorder, {}, {}, geometry), /Explicit registered shared-slot variant/);
assert.deepEqual(resolveQwenSharedSlotVariants(lookup), { gu: 'native_f32', down: 'native_f32' });
const pairPath = { decode: { steps: [
  { op: 'moe_shared_slot_gu', kernel: 'moe_shared_slot_gu_pair_f32.wgsl', entry: 'main' },
  { op: 'moe_shared_slot_down', kernel: 'moe_shared_slot_down_pair_f32.wgsl', entry: 'main' },
] }, prefill: { steps: [] } };
assert.equal(resolveQwenSharedSlot({ ...lookup, kernelPath: pairPath }), true);
assert.deepEqual(resolveQwenSharedSlotVariants({ ...lookup, kernelPath: pairPath }), { gu: 'pair_f32', down: 'pair_f32' });
assert.throws(() => resolveQwenSharedSlotVariants({ ...lookup, kernelPath: { decode: { steps: [gu] } } }), /moe_shared_slot_down/);

// Subgroup range, LDS, and NARROW_SUBGROUP constant contract checks for pair_f32 (GU + Down).
function makePairDevice({ hasSubgroups = true, maxStorage = 16384, maxInvocations = 256 } = {}) {
  return {
    features: hasSubgroups ? new Set(['subgroups']) : new Set(),
    limits: {
      maxComputeInvocationsPerWorkgroup: maxInvocations,
      maxComputeWorkgroupStorageSize: maxStorage,
      maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBufferBindingSize: 1 << 30,
    },
    queue: { submit() {}, writeBuffer() {}, onSubmittedWorkDone: async () => {} },
    createBindGroup() { return {}; },
    createBuffer() { return {}; },
    createShaderModule() { return {}; },
    createComputePipeline() { return {}; },
  };
}

const pairGeom = {
  numTokens: 1, numExperts: 8, topK: 4, hiddenSize: 2048, intermediateSize: 512, sharedSize: 512,
  swigluLimit: null, indices: null,
};

const originalGpuBufferUsage = Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage');
if (!globalThis.GPUBufferUsage) {
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { STORAGE: 0x80, COPY_SRC: 0x04, COPY_DST: 0x08, UNIFORM: 0x40 },
  });
}

try {
  // Negative cases: no subgroups, min < 8, missing caps, min > max, non-power-of-two, undersized LDS (< 32*17*16 + 128 = 8832).
  {
    const noSub = makePairDevice({ hasSubgroups: false });
    setDevice(noSub, { platformConfig: null, adapterInfo: { subgroupMinSize: 32, subgroupMaxSize: 32 } });
    await assert.rejects(
      executeSharedSlotGateUp({ device: noSub }, {}, {}, { ...pairGeom, variant: 'pair_f32' }),
      /Pair geometry requires subgroups/
    );
  }

  for (const [label, info] of [
    ['min=4 < 8', { subgroupMinSize: 4, subgroupMaxSize: 32 }],
    ['missing caps', {}],
    ['min > max', { subgroupMinSize: 32, subgroupMaxSize: 16 }],
    ['non-pow2 min', { subgroupMinSize: 12, subgroupMaxSize: 32 }],
    ['non-pow2 max', { subgroupMinSize: 8, subgroupMaxSize: 24 }],
  ]) {
    const dev = makePairDevice();
    setDevice(dev, { platformConfig: null, adapterInfo: info });
    await assert.rejects(
      executeSharedSlotGateUp({ device: dev }, {}, {}, { ...pairGeom, variant: 'pair_f32' }),
      /Pair geometry requires subgroups/,
      `GU pair_f32 must reject ${label}`
    );
    await assert.rejects(
      executeSharedSlotDown({ device: dev }, {}, {}, {}, { ...pairGeom, variant: 'pair_combine_residual_f32' }),
      /Pair geometry requires subgroups/,
      `Down pair_combine_residual_f32 must reject ${label}`
    );
  }

  // GU pair_f32 requires pairs*17*16 + 128 bytes (for hiddenSize=2048: 32*17*16 + 128 = 8832 B).
  {
    const exactNoScratch = makePairDevice({ maxStorage: 32 * 17 * 16 }); // 8704 < 8832
    setDevice(exactNoScratch, { platformConfig: null, adapterInfo: { subgroupMinSize: 8, subgroupMaxSize: 32 } });
    await assert.rejects(
      executeSharedSlotGateUp({ device: exactNoScratch }, {}, {}, { ...pairGeom, variant: 'pair_f32' }),
      /bounded staging/
    );
  }

  // Positive cases: [8,32], [16,32], [32,32], [32,64], [64,64] all pass subgroup & staging checks and advance to route indices validation.
  for (const [min, max] of [[8, 32], [16, 32], [32, 32], [32, 64], [64, 64]]) {
    const dev = makePairDevice({ maxStorage: 32 * 17 * 16 + 128 }); // exact 8832 B
    setDevice(dev, { platformConfig: null, adapterInfo: { subgroupMinSize: min, subgroupMaxSize: max } });
    await assert.rejects(
      executeSharedSlotGateUp({ device: dev }, {}, {}, { ...pairGeom, variant: 'pair_f32' }),
      /route indices/,
      `GU pair_f32 must accept [${min}, ${max}]`
    );
    await assert.rejects(
      executeSharedSlotDown({ device: dev }, {}, {}, {}, { ...pairGeom, variant: 'pair_combine_residual_f32' }),
      /route indices/,
      `Down pair_combine_residual_f32 must accept [${min}, ${max}]`
    );
  }

  // Deterministic sg_size in {8, 16, 32, 64} lane-ownership, slot-indexing, and cross-subgroup reduction parity.
  {
    const f32 = Math.fround;
    const simulateNarrowFold = (workgroupSize, partitionLanes, sgSize, values, op) => {
      assert.equal(workgroupSize % sgSize, 0);
      assert.equal(workgroupSize % partitionLanes, 0);
      const numGroups = workgroupSize / partitionLanes;
      const subsPerGroup = sgSize < partitionLanes ? partitionLanes / sgSize : 1;
      const scratch = new Float32Array(numGroups * subsPerGroup);
      const seenOwner = new Set();
      const intra = new Float32Array(workgroupSize);

      // Step 1: physical-subgroup lane mapping and intra-subgroup butterfly.
      const subSpan = Math.min(partitionLanes, sgSize);
      for (let sg = 0; sg < workgroupSize / sgSize; sg++) {
        for (let sgLane = 0; sgLane < sgSize; sgLane++) {
          const linear = sg * sgSize + sgLane;
          const groupIdx = Math.floor(linear / partitionLanes);
          const lane = linear % partitionLanes;
          const key = `${groupIdx}:${lane}`;
          assert.ok(!seenOwner.has(key), `duplicate logical lane ${key} at sgSize=${sgSize}`);
          seenOwner.add(key);

          // Exact butterfly over subSpan starting from groupIdx*partitionLanes + (lane & ~(subSpan-1)).
          const blockStart = groupIdx * partitionLanes + (lane & ~(subSpan - 1));
          let cur = Array.from({ length: subSpan }, (_, j) => f32(values[blockStart + j]));
          for (let offset = subSpan >> 1; offset > 0; offset >>= 1) {
            cur = cur.map((v, j) => op === 'max' ? Math.max(v, cur[j ^ offset]) : f32(v + cur[j ^ offset]));
          }
          const reduced = cur[lane & (subSpan - 1)];
          intra[linear] = reduced;
          if (sgSize < partitionLanes && sgLane === 0) {
            const subInGroup = Math.floor(lane / sgSize);
            scratch[groupIdx * subsPerGroup + subInGroup] = reduced;
          }
        }
      }
      assert.equal(seenOwner.size, workgroupSize);

      // Step 2: cross-subgroup fold at group leader.
      const out = new Float32Array(numGroups);
      for (let g = 0; g < numGroups; g++) {
        if (sgSize >= partitionLanes) {
          out[g] = intra[g * partitionLanes];
        } else {
          let acc = op === 'max' ? -Infinity : 0;
          for (let s = 0; s < subsPerGroup; s++) {
            const v = scratch[g * subsPerGroup + s];
            acc = op === 'max' ? Math.max(acc, v) : f32(acc + v);
          }
          out[g] = acc;
        }
      }
      return out;
    };

    const inputs128 = Float32Array.from({ length: 128 }, (_, i) => f32(Math.sin((i + 1) * 0.37) * 1.5));
    const inputs256 = Float32Array.from({ length: 256 }, (_, i) => f32(Math.cos((i + 1) * 0.23) * 2.0));
    const refGu = simulateNarrowFold(128, 32, 32, inputs128, 'sum');
    const refAttnSum = simulateNarrowFold(256, 32, 32, inputs256, 'sum');
    const refAttnMax = simulateNarrowFold(256, 32, 32, inputs256, 'max');

    for (const sgSize of [8, 16, 32, 64]) {
      const guOut = simulateNarrowFold(128, 32, sgSize, inputs128, 'sum');
      const sumOut = simulateNarrowFold(256, 32, sgSize, inputs256, 'sum');
      const maxOut = simulateNarrowFold(256, 32, sgSize, inputs256, 'max');
      for (let i = 0; i < refGu.length; i++) {
        assert.ok(Math.abs(guOut[i] - refGu[i]) <= 1e-5, `GU sum drift sg=${sgSize} row=${i}`);
      }
      for (let i = 0; i < refAttnSum.length; i++) {
        assert.ok(Math.abs(sumOut[i] - refAttnSum[i]) <= 1e-5, `Attn sum drift sg=${sgSize} group=${i}`);
        assert.equal(maxOut[i], refAttnMax[i], `Attn max mismatch sg=${sgSize} group=${i}`);
      }
    }
  }
} finally {
  setDevice(null, { platformConfig: null });
  if (originalGpuBufferUsage) Object.defineProperty(globalThis, 'GPUBufferUsage', originalGpuBufferUsage);
  else delete globalThis.GPUBufferUsage;
}

console.log('shared slot contract checks passed (CPU only)');
