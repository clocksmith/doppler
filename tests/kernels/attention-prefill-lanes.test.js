// The virtual-32-lane prefill and decode attention kernels against an independent CPU
// reference, for every mask and storage layout they accept across Wave32 and Wave64+ GPUs.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { supportsSubgroupPartitions } from '../../src/gpu/kernels/kernel-geometry.js';
import { getKernelConfig } from '../../src/gpu/kernels/kernel-configs.js';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';

const requireGpu = process.argv.includes('--require-gpu');
const probe = await probeNodeGPU();
const capabilities = probe.ready ? getKernelCapabilities() : null;
const reason = !probe.ready ? probe.reason
  : !capabilities.hasF16 || !supportsSubgroupPartitions(capabilities, 32)
    ? 'needs shader-f16, subgroup_id, and 32-lane subgroup partitions'
    : null;

const HEADS_PER_KV = 2;
const shapes = [
  { T: 1, S: 1 },
  { T: 7, S: 17 },
  { T: 9, S: 33, start: 24 },
  { T: 33, S: 33, softcap: 0.03 },
  { T: 17, S: 64, start: 47, window: 16 },
  { T: 8, S: 8, causal: false },
  { T: 8, S: 17, spanStart: 0, spanLength: 17 },
  { T: 17, S: 17, kvStart: 32, start: 32 },
  { T: 17, S: 33, start: 16, pageSize: 8 },
  { T: 9, S: 24, start: 40, window: 32, kvStart: 25, ring: true },
  { T: 21, S: 40, liveLength: 21 },
  { T: 9, S: 16, liveLength: 0 },
  { T: 9, S: 8, start: 40, window: 8 },
  { T: 23, S: 23, packed: [5, 1, 9, 8] },
  { T: 10, S: 10, packed: [1, 2, 1, 2, 1, 3] },
];

const decodeShapes = [
  { T: 1, S: 1 },
  { T: 1, S: 5, start: 4 },
  { T: 1, S: 32, start: 31 },
  { T: 1, S: 211, start: 210 },
  { T: 1, S: 211, start: 100 },
  { T: 1, S: 211, start: 210, softcap: 0.03 },
  { T: 1, S: 90, start: 89, window: 40 },
  { T: 1, S: 48, start: 71, kvStart: 24, window: 48, ring: true },
  { T: 1, S: 67, start: 66, pageSize: 8 },
  { T: 1, S: 67, liveLength: 50, causal: false },
  { T: 1, S: 16, liveLength: 0 },
  { T: 1, S: 8, start: 40, window: 8 },
];

function reference({ shape, D, H, KV, q, k, v, pages, starts }) {
  const start = shape.start ?? 0, kvStart = shape.kvStart ?? 0, S = shape.liveLength ?? shape.S;
  const stored = (key) => {
    if (shape.ring) return key % shape.window;
    return shape.pageSize ? pages[Math.floor(key / shape.pageSize)] * shape.pageSize + key % shape.pageSize : key;
  };
  const out = new Float64Array(shape.T * H * D);
  for (let query = 0; query < shape.T; query++) {
    const position = query + start;
    for (let head = 0; head < H; head++) {
      const kvHead = Math.floor(head / HEADS_PER_KV), scores = [], keys = [];
      for (let index = 0; index < S; index++) {
        const key = index + kvStart;
        const inSpan = (value) => shape.spanLength && value >= shape.spanStart && value < shape.spanStart + shape.spanLength;
        if (shape.causal !== false && key > position && !(inSpan(position) && inSpan(key))) continue;
        if (shape.window && key + shape.window <= position) continue;
        if (starts && key < starts[query]) continue;
        let score = 0;
        for (let d = 0; d < D; d++) score += q[(query * H + head) * D + d] * k[(stored(key) * KV + kvHead) * D + d];
        score /= Math.sqrt(D);
        scores.push(shape.softcap ? Math.tanh(score / shape.softcap) * shape.softcap : score);
        keys.push(key);
      }
      if (keys.length === 0) continue;
      const maximum = Math.max(...scores), weights = scores.map((score) => Math.exp(score - maximum));
      const total = weights.reduce((sum, weight) => sum + weight, 0);
      keys.forEach((key, i) => {
        for (let d = 0; d < D; d++) {
          out[(query * H + head) * D + d] += weights[i] / total * v[(stored(key) * KV + kvHead) * D + d];
        }
      });
    }
  }
  return out;
}

if (reason) {
  assert(!requireGpu, reason);
  console.log(`attention-prefill-lanes: skipped (${reason})`);
} else {
  const device = getDevice(), errors = [], rows = [];
  device.addEventListener('uncapturederror', (event) => errors.push(event.error.message));
  try {
    for (const [variant, D] of [['prefill_lanes64_f16kv', 64], ['prefill_lanes128_f16kv', 128], ['prefill_lanes256_f16kv', 256],
      ['decode_lanes64_f16kv', 64]]) {
      const config = getKernelConfig('attention', variant), decode = variant.startsWith('decode');
      const code = await readFile(new URL(`../../src/gpu/kernels/${config.shaderFile}`, import.meta.url), 'utf8');
      const module = device.createShaderModule({ code });
      const queriesPerGroup = config.variantMetadata.queryBlockSize ?? 1;
      const pipeline = await device.createComputePipelineAsync({
        layout: 'auto', compute: { module, entryPoint: 'main', constants: { HEAD_DIM: D } },
      });
      for (const shape of decode ? decodeShapes : shapes) {
        const { T, S } = shape, H = 4, KV = H / HEADS_PER_KV, kvStart = shape.kvStart ?? 0, owned = [];
        const rowsStored = shape.ring ? shape.window : Math.ceil((S + kvStart) / 8) * 8;
        const make = (data, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) => {
          const buffer = device.createBuffer({ size: Math.max(16, data.byteLength), usage });
          device.queue.writeBuffer(buffer, 0, data);
          owned.push(buffer);
          return buffer;
        };
        try {
          const q = Float32Array.from({ length: T * H * D }, (_, i) => Math.sin(i * 0.19) * 0.7);
          const kHalf = Uint16Array.from({ length: rowsStored * KV * D }, (_, i) => float32ToFloat16(Math.cos(i * 0.13) * 0.6));
          const vHalf = Uint16Array.from({ length: kHalf.length }, (_, i) => float32ToFloat16(Math.sin(i * 0.11) * 0.8));
          const pages = Uint32Array.from({ length: Math.ceil(rowsStored / 8) }, (_, i, n = Math.ceil(rowsStored / 8)) => n - 1 - i);
          const starts = shape.packed
            ? Uint32Array.from(shape.packed.flatMap((length, i, all) => {
              const first = all.slice(0, i).reduce((sum, value) => sum + value, 0);
              return Array(length).fill(first);
            }))
            : null;
          const uniforms = new ArrayBuffer(80), view = new DataView(uniforms);
          const layout = starts ? 3 : shape.pageSize ? 2 : shape.ring ? 1 : 0;
          [H, KV, D, S, T, 0, shape.causal === false ? 0 : 1, shape.start ?? 0, 0, shape.window ?? 0, shape.liveLength != null ? 1 : 0,
            kvStart, shape.pageSize ?? 0, layout, shape.spanStart ?? 0, shape.spanLength ?? 0]
            .forEach((value, i) => view.setUint32(i * 4, value, true));
          view.setFloat32(20, 1 / Math.sqrt(D), true);
          view.setFloat32(32, shape.softcap ?? 0, true);
          const output = make(new Float32Array(q.length));
          const buffers = [make(uniforms, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST), make(q), make(kHalf), make(vHalf), output,
            make(new Uint32Array([shape.liveLength ?? 0, 0, 0, 0])), make(starts ?? pages)];
          const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
            entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
          const staging = device.createBuffer({ size: q.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          owned.push(staging);
          const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, bindGroup);
          pass.dispatchWorkgroups(Math.ceil(T / queriesPerGroup) * H);
          pass.end();
          encoder.copyBufferToBuffer(output, 0, staging, 0, q.byteLength);
          device.queue.submit([encoder.finish()]);
          await staging.mapAsync(GPUMapMode.READ);
          const actual = new Float32Array(staging.getMappedRange().slice(0));
          staging.unmap();
          const expected = reference({ shape, D, H, KV, q, pages, starts,
            k: Float32Array.from(kHalf, float16ToFloat32), v: Float32Array.from(vHalf, float16ToFloat32) });
          let maxAbsError = 0;
          for (let i = 0; i < actual.length; i++) {
            const error = Math.abs(actual[i] - expected[i]);
            assert(error <= 5e-6, `${JSON.stringify({ D, ...shape })} output ${i}: ${actual[i]} vs ${expected[i]}`);
            maxAbsError = Math.max(maxAbsError, error);
          }
          rows.push({ D, ...shape, maxAbsError });
        } finally {
          for (const buffer of owned) buffer.destroy();
        }
      }
    }
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({ passed: true, scope: 'Attention operator only', rows }));
  } finally {
    destroyDevice();
  }
}
