import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { readBuffer } from '../../src/memory/buffer-pool.js';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';

const requireGpu = process.argv.includes('--require-gpu');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`matmul-register-tiled-gpu: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
const caps = getKernelCapabilities();
if (!caps?.hasF16) {
  assert(!requireGpu, 'shader-f16 is required for register-tiled f16 matmuls');
  console.log('matmul-register-tiled-gpu: skipped (no shader-f16)');
  destroyDevice();
  releaseNodeWebGPU();
  process.exit(0);
}

const gpuErrors = [];
device.addEventListener('uncapturederror', (event) => gpuErrors.push(event.error.message));

const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
const CANARY_F32 = 9001.25;
const CANARY_F16 = float32ToFloat16(300.5);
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

function makeUniform(M, N, K, alpha, owned) {
  const buf = new ArrayBuffer(32);
  const dv = new DataView(buf);
  dv.setUint32(0, M, true);
  dv.setUint32(4, N, true);
  dv.setUint32(8, K, true);
  dv.setFloat32(12, alpha, true);
  dv.setUint32(16, 1, true);
  return makeBuf(new Uint8Array(buf), owned, UNIFORM);
}

function makePoisonedOut(count, isF16, owned) {
  if (isF16) {
    const arr = new Uint16Array(Math.ceil((count + CANARY_COUNT) / 2) * 2);
    arr.fill(0x7e00, 0, count);
    arr.fill(CANARY_F16, count, count + CANARY_COUNT);
    return makeBuf(arr, owned);
  }
  const arr = new Float32Array(count + CANARY_COUNT);
  arr.fill(Number.NaN, 0, count);
  arr.fill(CANARY_F32, count);
  return makeBuf(arr, owned);
}

function packF16(f32) {
  const u16 = new Uint16Array(Math.ceil(f32.length / 2) * 2);
  const eff = new Float32Array(f32.length);
  for (let i = 0; i < f32.length; i++) {
    u16[i] = float32ToFloat16(f32[i]);
    eff[i] = float16ToFloat32(u16[i]);
  }
  return { u16, eff };
}

function matmulTransposedCpuF64(a, b, M, N, K, alpha) {
  const out = new Float64Array(M * N);
  for (let r = 0; r < M; r++) {
    for (let c = 0; c < N; c++) {
      let sum = 0;
      for (let k = 0; k < K; k++) {
        sum += a[r * K + k] * b[c * K + k];
      }
      out[r * N + c] = sum * alpha;
    }
  }
  return out;
}

const CASES = [
  { M: 1, N: 1, K: 1, alpha: 1.0 },
  { M: 3, N: 5, K: 7, alpha: -0.75 },
  { M: 4, N: 4, K: 15, alpha: 1.0 },
  { M: 5, N: 7, K: 16, alpha: 0.5 },
  { M: 63, N: 65, K: 17, alpha: 1.0 },
  { M: 64, N: 64, K: 31, alpha: -1.25 },
  { M: 64, N: 64, K: 32, alpha: 1.0 },
  { M: 65, N: 63, K: 33, alpha: 0.875 },
  { M: 67, N: 131, K: 48, alpha: 1.0 },
  { M: 67, N: 131, K: 49, alpha: -0.375 },
  { M: 128, N: 128, K: 64, alpha: 1.0 },
  { M: 130, N: 151, K: 200, alpha: 0.625 },
];

const TARGETS = [
  { id: 'matmul_f16w_f32a_tiled#main', file: 'matmul_f16w_f32a_tiled.wgsl', aType: 'f32', cType: 'f32' },
  { id: 'matmul_f16_tiled#main', file: 'matmul_f16_tiled.wgsl', aType: 'f16', cType: 'f16' },
];

const summary = {};

try {
  for (const tgt of TARGETS) {
    const code = await fs.readFile(new URL(`../../src/gpu/kernels/${tgt.file}`, import.meta.url), 'utf8');
    const mod = device.createShaderModule({ code });
    const pipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: mod, entryPoint: 'main' },
    });

    let worstErr = 0;
    const isF16Out = tgt.cType === 'f16';
    for (let ci = 0; ci < CASES.length; ci++) {
      const c = CASES[ci];
      const owned = [];
      try {
        const aRaw = Float32Array.from({ length: c.M * c.K }, (_, i) => Math.fround(Math.sin((i + 1) * 0.17 + ci) * 0.45));
        const bRaw = Float32Array.from({ length: c.N * c.K }, (_, i) => Math.fround(Math.cos((i + 1) * 0.13 - ci) * 0.35));

        const aPacked = tgt.aType === 'f16' ? packF16(aRaw) : { u16: null, eff: aRaw };
        const bPacked = packF16(bRaw);

        const aBuf = makeBuf(tgt.aType === 'f16' ? aPacked.u16 : aRaw, owned);
        const bBuf = makeBuf(bPacked.u16, owned);
        const uBuf = makeUniform(c.M, c.N, c.K, c.alpha, owned);
        const outCount = c.M * c.N;
        const outBuf = makePoisonedOut(outCount, isF16Out, owned);

        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [uBuf, aBuf, bBuf, outBuf].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        const wgX = Math.ceil(c.M / 64) + 1;
        const wgY = Math.ceil(c.N / 64) + 1;
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wgX, wgY, 1);
        pass.end();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();

        const readBytes = Math.ceil(((outCount + CANARY_COUNT) * (isF16Out ? 2 : 4)) / 4) * 4;
        const raw = await readBuffer(outBuf, readBytes);
        const got = isF16Out
          ? Float32Array.from(new Uint16Array(raw, 0, outCount), float16ToFloat32)
          : new Float32Array(raw, 0, outCount);

        if (isF16Out) {
          const tail = new Uint16Array(raw, 0, outCount + CANARY_COUNT);
          for (let i = 0; i < CANARY_COUNT; i++) {
            assert.equal(tail[outCount + i], CANARY_F16, `${tgt.id} case ${ci} f16 canary ${i} corrupted`);
          }
        } else {
          const tail = new Float32Array(raw, outCount * 4, CANARY_COUNT);
          for (let i = 0; i < CANARY_COUNT; i++) {
            assert.equal(tail[i], CANARY_F32, `${tgt.id} case ${ci} f32 canary ${i} corrupted`);
          }
        }

        const ref = matmulTransposedCpuF64(aPacked.eff, bPacked.eff, c.M, c.N, c.K, c.alpha);
        const tol = isF16Out ? 2e-2 : 1e-4;
        for (let i = 0; i < outCount; i++) {
          assert.ok(Number.isFinite(got[i]), `${tgt.id} case ${ci}[${i}] non-finite`);
          const err = Math.abs(got[i] - ref[i]);
          assert.ok(err <= tol + 5e-3 * Math.abs(ref[i]), `${tgt.id} case ${ci}[${i}] got=${got[i]} want=${ref[i]} err=${err}`);
          if (err > worstErr) worstErr = err;
        }
      } finally {
        owned.forEach((b) => b.destroy());
      }
    }
    summary[tgt.id] = { cases: CASES.length, worstErr: Number(worstErr.toExponential(3)) };
  }

  assert.deepEqual(gpuErrors, [], `WebGPU validation errors: ${gpuErrors.join('; ')}`);
  console.log(JSON.stringify({ test: 'matmul-register-tiled-gpu', passed: true, summary }));
} finally {
  destroyDevice();
  releaseNodeWebGPU();
}
