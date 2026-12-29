import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, destroyDevice } from '../../src/gpu/device.js';
import { readBuffer } from '../../src/memory/buffer-pool.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';

// 1. Static shader contract assertions (always run).
const tiledCode = await fs.readFile(
  new URL('../../src/gpu/kernels/matmul_f32_tiled.wgsl', import.meta.url),
  'utf8'
);
const baseCode = await fs.readFile(
  new URL('../../src/gpu/kernels/matmul_f32.wgsl', import.meta.url),
  'utf8'
);

assert.doesNotMatch(tiledCode, /\benable\s+f16\s*;/);
assert.match(tiledCode, /@workgroup_size\(\s*WG_X\s*,\s*WG_Y\s*,\s*1\s*\)/);
assert.match(tiledCode, /const WG_X:\s*u32\s*=\s*16u;/);
assert.match(tiledCode, /const WG_Y:\s*u32\s*=\s*16u;/);
assert.match(tiledCode, /const TILE_M:\s*u32\s*=\s*64u;/);
assert.match(tiledCode, /const TILE_N:\s*u32\s*=\s*64u;/);
assert.match(tiledCode, /const TILE_K:\s*u32\s*=\s*16u;/);
assert.match(tiledCode, /const STRIDE:\s*u32\s*=\s*65u;/);
assert.match(tiledCode, /var<workgroup>\s+tileA:\s*array<f32,\s*TILE_K\s*\*\s*STRIDE>;/);
assert.match(tiledCode, /var<workgroup>\s+tileB:\s*array<f32,\s*TILE_K\s*\*\s*STRIDE>;/);
assert.match(tiledCode, /@binding\(3\)\s*var<storage,\s*read_write>\s*C:\s*array<f32>;/);
assert.doesNotMatch(tiledCode, /select\([^;]*\b(?:A|B)\[/);
const ldsBytes = 16 * 65 * 4 + 16 * 65 * 4;
assert.equal(ldsBytes, 8320);
assert.ok(ldsBytes < 16384);

const requireGpu = process.argv.includes('--require-gpu');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`matmul-f32-tiled-gpu: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
const gpuErrors = [];
device.addEventListener('uncapturederror', (event) => gpuErrors.push(event.error.message));

const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
const CANARY_F32 = 9001.25;
const CANARY_COUNT = 16;

function makeBuf(data, owned, usage = STORAGE) {
  const byteLen = Math.max(16, Math.ceil(data.byteLength / 4) * 4);
  const buf = device.createBuffer({ size: byteLen, usage });
  const padded = new Uint8Array(byteLen);
  padded.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  device.queue.writeBuffer(buf, 0, padded);
  owned.push(buf);
  return buf;
}

function makeUniform(M, N, K, alpha, transposeB, owned) {
  const buf = new ArrayBuffer(32);
  const dv = new DataView(buf);
  dv.setUint32(0, M, true);
  dv.setUint32(4, N, true);
  dv.setUint32(8, K, true);
  dv.setFloat32(12, alpha, true);
  dv.setUint32(16, transposeB ? 1 : 0, true);
  return makeBuf(new Uint8Array(buf), owned, UNIFORM);
}

function makePoisonedOut(count, owned) {
  const arr = new Float32Array(count + CANARY_COUNT);
  arr.fill(Number.NaN, 0, count);
  arr.fill(CANARY_F32, count);
  return makeBuf(arr, owned);
}

function matmulCpuRef(a, b, M, N, K, alpha, transposeB) {
  const out = new Float32Array(M * N);
  for (let r = 0; r < M; r++) {
    for (let c = 0; c < N; c++) {
      let sum = 0;
      for (let k = 0; k < K; k++) {
        const bv = transposeB ? b[c * K + k] : b[k * N + c];
        sum += a[r * K + k] * bv;
      }
      out[r * N + c] = Math.fround(sum * alpha);
    }
  }
  return out;
}

const CASES = [
  { M: 1, N: 1, K: 0, alpha: 1.0, transposeB: false },
  { M: 1, N: 1, K: 1, alpha: 1.0, transposeB: true },
  { M: 1, N: 17, K: 3, alpha: 0.5, transposeB: false },
  { M: 17, N: 1, K: 17, alpha: 0.5, transposeB: true },
  { M: 63, N: 65, K: 19, alpha: 1.0, transposeB: false },
  { M: 63, N: 65, K: 19, alpha: 1.0, transposeB: true },
  { M: 64, N: 64, K: 64, alpha: 1.0, transposeB: false },
  { M: 64, N: 64, K: 64, alpha: 0.5, transposeB: true },
  { M: 65, N: 131, K: 67, alpha: 1.0, transposeB: false },
  { M: 65, N: 131, K: 67, alpha: 0.5, transposeB: true },
  { M: 131, N: 17, K: 131, alpha: 1.0, transposeB: false },
  { M: 131, N: 131, K: 131, alpha: 0.5, transposeB: true },
];

try {
  const tiledPipe = device.createComputePipeline({
    layout: 'auto',
    compute: { module: device.createShaderModule({ code: tiledCode }), entryPoint: 'main' },
  });
  const basePipe = device.createComputePipeline({
    layout: 'auto',
    compute: { module: device.createShaderModule({ code: baseCode }), entryPoint: 'main' },
  });

  let worstCpuErr = 0;
  let worstVsBase = 0;
  let totalElements = 0;

  for (let ci = 0; ci < CASES.length; ci++) {
    const c = CASES[ci];
    const owned = [];
    try {
      const a = Float32Array.from({ length: Math.max(1, c.M * c.K) }, (_, i) => Math.fround(Math.sin((i + 1) * 0.17 + ci) * 0.5));
      const b = Float32Array.from({ length: Math.max(1, c.N * c.K) }, (_, i) => Math.fround(Math.cos((i + 1) * 0.11 - ci) * 0.5));
      const uBuf = makeUniform(c.M, c.N, c.K, c.alpha, c.transposeB, owned);
      const aBuf = makeBuf(a, owned);
      const bBuf = makeBuf(b, owned);
      const outCount = c.M * c.N;
      const tiledOut = makePoisonedOut(outCount, owned);
      const baseOut = makePoisonedOut(outCount, owned);

      const tiledBg = device.createBindGroup({
        layout: tiledPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: aBuf } },
          { binding: 2, resource: { buffer: bBuf } },
          { binding: 3, resource: { buffer: tiledOut } },
        ],
      });
      const baseBg = device.createBindGroup({
        layout: basePipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: aBuf } },
          { binding: 2, resource: { buffer: bBuf } },
          { binding: 3, resource: { buffer: baseOut } },
        ],
      });

      // Over-dispatch by +1 workgroup on both X (M) and Y (N) to verify OOB safety and matrix-tile axis order.
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(tiledPipe);
      pass.setBindGroup(0, tiledBg);
      pass.dispatchWorkgroups(Math.ceil(c.M / 64) + 1, Math.ceil(c.N / 64) + 1, 1);
      pass.setPipeline(basePipe);
      pass.setBindGroup(0, baseBg);
      pass.dispatchWorkgroups(Math.ceil(c.M / 16), Math.ceil(c.N / 16), 1);
      pass.end();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();

      const readBytes = (outCount + CANARY_COUNT) * 4;
      const tiledRaw = await readBuffer(tiledOut, readBytes);
      const baseRaw = await readBuffer(baseOut, readBytes);
      const got = new Float32Array(tiledRaw, 0, outCount);
      const baseGot = new Float32Array(baseRaw, 0, outCount);
      const tail = new Float32Array(tiledRaw, outCount * 4, CANARY_COUNT);
      for (let i = 0; i < CANARY_COUNT; i++) {
        assert.equal(tail[i], CANARY_F32, `case ${ci} canary ${i} corrupted`);
      }

      const ref = matmulCpuRef(a, b, c.M, c.N, c.K, c.alpha, c.transposeB);
      for (let i = 0; i < outCount; i++) {
        assert.ok(Number.isFinite(got[i]), `case ${ci}[${i}] non-finite`);
        const cpuErr = Math.abs(got[i] - ref[i]);
        assert.ok(cpuErr <= 1e-4 + 1e-5 * Math.abs(ref[i]), `case ${ci}[${i}] got=${got[i]} ref=${ref[i]} err=${cpuErr}`);
        if (cpuErr > worstCpuErr) worstCpuErr = cpuErr;
        const baseErr = Math.abs(got[i] - baseGot[i]);
        assert.ok(baseErr <= 1e-5 + 1e-6 * Math.abs(baseGot[i]), `case ${ci}[${i}] got=${got[i]} base=${baseGot[i]} err=${baseErr}`);
        if (baseErr > worstVsBase) worstVsBase = baseErr;
      }
      totalElements += outCount;
    } finally {
      owned.forEach((b) => b.destroy());
    }
  }

  assert.deepEqual(gpuErrors, [], `WebGPU validation errors: ${gpuErrors.join('; ')}`);
  console.log(JSON.stringify({
    test: 'matmul-f32-tiled-gpu',
    passed: true,
    cases: CASES.length,
    totalElements,
    worstCpuErr: Number(worstCpuErr.toExponential(3)),
    worstVsBase: Number(worstVsBase.toExponential(3)),
  }));
} finally {
  destroyDevice();
  releaseNodeWebGPU();
}
