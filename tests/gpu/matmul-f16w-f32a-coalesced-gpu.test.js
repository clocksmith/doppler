import assert from 'node:assert/strict';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { unifiedKernelWrapper } from '../../src/gpu/kernels/kernel-execution.js';
import { readBuffer } from '../../src/memory/buffer-pool.js';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';

const requireGpu = process.argv.includes('--require-gpu');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`matmul-f16w-f32a-coalesced-gpu: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
const caps = getKernelCapabilities();
if (!caps?.hasF16) {
  assert(!requireGpu, 'shader-f16 is required for matmul_f16w_f32a');
  console.log('matmul-f16w-f32a-coalesced-gpu: skipped (no shader-f16)');
  destroyDevice();
  releaseNodeWebGPU();
  process.exit(0);
}

const gpuErrors = [];
device.addEventListener('uncapturederror', (event) => gpuErrors.push(event.error.message));

const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const CANARY_F32 = 9001.25;
const CANARY_COUNT = 16;

function makeBuf(data, owned) {
  const byteLen = Math.max(16, Math.ceil(data.byteLength / 4) * 4);
  const buf = device.createBuffer({ size: byteLen, usage });
  const padded = new Uint8Array(byteLen);
  padded.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  device.queue.writeBuffer(buf, 0, padded);
  owned.push(buf);
  return buf;
}

function makePoisonedF32(count, owned) {
  const arr = new Float32Array(count + CANARY_COUNT);
  arr.fill(Number.NaN, 0, count);
  arr.fill(CANARY_F32, count);
  return makeBuf(arr, owned);
}

function makeA(M, K, seed) {
  return Float32Array.from({ length: M * K }, (_, i) => Math.fround(Math.sin((i + 1) * 0.17 + seed) * 1.5));
}

function makeBF16(rows, cols, seed) {
  const u16 = new Uint16Array(Math.ceil((rows * cols) / 2) * 2);
  const eff = new Float32Array(rows * cols);
  for (let i = 0; i < rows * cols; i++) {
    const val = Math.cos((i + 1) * 0.13 - seed) * 1.25;
    u16[i] = float32ToFloat16(val);
    eff[i] = float16ToFloat32(u16[i]);
  }
  return { u16, eff };
}

function matmulCpuF64(a, bEff, M, N, K, alpha, transposeB) {
  const out = new Float64Array(M * N);
  for (let r = 0; r < M; r++) {
    for (let c = 0; c < N; c++) {
      let sum = 0;
      for (let k = 0; k < K; k++) {
        const bVal = transposeB ? bEff[c * K + k] : bEff[k * N + c];
        sum += a[r * K + k] * bVal;
      }
      out[r * N + c] = sum * alpha;
    }
  }
  return out;
}

const cases = [
  { M: 1, N: 1, K: 1, alpha: 1.0, transposeB: 0, tile: 16 },
  { M: 1, N: 1, K: 1, alpha: 0.375, transposeB: 1, tile: 16 },
  { M: 1, N: 35, K: 33, alpha: 1.0, transposeB: 0, tile: 16 },
  { M: 1, N: 35, K: 33, alpha: -0.75, transposeB: 1, tile: 16 },
  { M: 7, N: 15, K: 17, alpha: 1.0, transposeB: 0, tile: 16 },
  { M: 7, N: 15, K: 17, alpha: -1.25, transposeB: 1, tile: 16 },
  { M: 16, N: 16, K: 16, alpha: 1.0, transposeB: 0, tile: 16 },
  { M: 16, N: 16, K: 16, alpha: 0.5, transposeB: 1, tile: 16 },
  { M: 17, N: 35, K: 19, alpha: 1.0, transposeB: 0, tile: 16 },
  { M: 17, N: 35, K: 19, alpha: 0.875, transposeB: 1, tile: 16 },
  { M: 35, N: 17, K: 19, alpha: 1.0, transposeB: 0, tile: 16 },
  { M: 35, N: 17, K: 19, alpha: -0.375, transposeB: 1, tile: 16 },
  { M: 17, N: 31, K: 33, alpha: 1.0, transposeB: 0, tile: 16 },
  { M: 17, N: 31, K: 33, alpha: 0.75, transposeB: 1, tile: 16 },
  { M: 33, N: 64, K: 129, alpha: 1.0, transposeB: 0, tile: 16 },
  { M: 33, N: 64, K: 129, alpha: 1.125, transposeB: 1, tile: 16 },
  { M: 64, N: 129, K: 128, alpha: 1.0, transposeB: 0, tile: 16 },
  { M: 64, N: 129, K: 128, alpha: -0.625, transposeB: 1, tile: 16 },
  { M: 15, N: 17, K: 31, alpha: 1.0, transposeB: 0, tile: 8 },
  { M: 15, N: 17, K: 31, alpha: 0.375, transposeB: 1, tile: 8 },
  { M: 31, N: 33, K: 64, alpha: 1.0, transposeB: 0, tile: 8 },
  { M: 31, N: 33, K: 64, alpha: -0.5, transposeB: 1, tile: 8 },
];

const summary = { cases: cases.length, maxAbsT0: 0, maxAbsT1: 0 };

try {
  for (let ci = 0; ci < cases.length; ci++) {
    const c = cases[ci];
    const owned = [];
    try {
      const a = makeA(c.M, c.K, ci + 1);
      const b = makeBF16(c.transposeB ? c.N : c.K, c.transposeB ? c.K : c.N, ci + 3);
      const outBuf = makePoisonedF32(c.M * c.N, owned);
      const wgX = Math.ceil(c.M / c.tile) + 1;
      const wgY = Math.ceil(c.N / c.tile) + 1;
      await unifiedKernelWrapper(
        'matmul',
        device,
        'f16w_f32a',
        [makeBuf(a, owned), makeBuf(b.u16, owned), outBuf],
        { M: c.M, N: c.N, K: c.K, alpha: c.alpha, transpose_b: c.transposeB, _pad0: 0, _pad1: 0, _pad2: 0 },
        [wgX, wgY, 1],
        { TILE_SIZE: c.tile }
      );
      const got = new Float32Array(await readBuffer(outBuf, (c.M * c.N + CANARY_COUNT) * 4));
      for (let i = c.M * c.N; i < c.M * c.N + CANARY_COUNT; i++) {
        assert.equal(got[i], CANARY_F32, `case ${ci} canary corrupted at ${i}: ${got[i]}`);
      }
      const ref = matmulCpuF64(a, b.eff, c.M, c.N, c.K, c.alpha, c.transposeB === 1);
      let maxAbs = 0;
      for (let i = 0; i < ref.length; i++) {
        assert.ok(Number.isFinite(got[i]), `case ${ci}[${i}] non-finite: ${got[i]}`);
        const err = Math.abs(got[i] - ref[i]);
        assert.ok(
          err <= 1e-4 + 1e-4 * Math.abs(ref[i]),
          `case ${ci}(M=${c.M},N=${c.N},K=${c.K},t=${c.transposeB},tile=${c.tile})[${i}] got=${got[i]} want=${ref[i]} err=${err}`
        );
        if (err > maxAbs) maxAbs = err;
      }
      if (c.transposeB === 0) summary.maxAbsT0 = Math.max(summary.maxAbsT0, maxAbs);
      else summary.maxAbsT1 = Math.max(summary.maxAbsT1, maxAbs);
    } finally {
      owned.forEach((buf) => buf.destroy());
    }
  }

  assert.deepEqual(gpuErrors, [], `WebGPU validation errors: ${gpuErrors.join('; ')}`);
  console.log(JSON.stringify({ test: 'matmul-f16w-f32a-coalesced-gpu', passed: true, summary }));
} finally {
  destroyDevice();
  releaseNodeWebGPU();
}
