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
  console.log(`matmul-tiled-coalesced-gpu: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
const caps = getKernelCapabilities();
if (!caps?.hasF16) {
  assert(!requireGpu, 'shader-f16 is required for matmul_f16');
  console.log('matmul-tiled-coalesced-gpu: skipped (no shader-f16)');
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

function makeUniform(M, N, K, alpha, transposeB, owned) {
  const buf = new ArrayBuffer(32);
  const dv = new DataView(buf);
  dv.setUint32(0, M, true);
  dv.setUint32(4, N, true);
  dv.setUint32(8, K, true);
  dv.setFloat32(12, alpha, true);
  dv.setUint32(16, transposeB, true);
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

function packBF16(f32) {
  const u32 = new Uint32Array(Math.ceil(f32.length / 2));
  const eff = new Float32Array(f32.length);
  const scratch = new Float32Array(1);
  const scratchU32 = new Uint32Array(scratch.buffer);
  for (let i = 0; i < f32.length; i++) {
    scratch[0] = f32[i];
    const bf16Bits = (scratchU32[0] >>> 16) & 0xffff;
    if ((i & 1) === 0) u32[i >> 1] = bf16Bits;
    else u32[i >> 1] |= bf16Bits << 16;
    scratchU32[0] = bf16Bits << 16;
    eff[i] = scratch[0];
  }
  return { u32, eff };
}

function matmulCpuF64(a, b, M, N, K, alpha, transposeB) {
  const out = new Float64Array(M * N);
  for (let r = 0; r < M; r++) {
    for (let c = 0; c < N; c++) {
      let sum = 0;
      for (let k = 0; k < K; k++) {
        sum += a[r * K + k] * b[transposeB ? c * K + k : k * N + c];
      }
      out[r * N + c] = sum * alpha;
    }
  }
  return out;
}

const CASES = [
  { M: 1, N: 1, K: 1, alpha: 1.0, tb: 0, tile: 16 },
  { M: 1, N: 1, K: 1, alpha: 0.375, tb: 1, tile: 16 },
  { M: 1, N: 35, K: 33, alpha: 1.0, tb: 0, tile: 16 },
  { M: 1, N: 35, K: 33, alpha: -0.75, tb: 1, tile: 16 },
  { M: 7, N: 15, K: 17, alpha: 1.0, tb: 0, tile: 16 },
  { M: 7, N: 15, K: 17, alpha: -1.25, tb: 1, tile: 16 },
  { M: 16, N: 16, K: 16, alpha: 1.0, tb: 0, tile: 16 },
  { M: 16, N: 16, K: 16, alpha: 0.5, tb: 1, tile: 16 },
  { M: 17, N: 35, K: 19, alpha: 1.0, tb: 0, tile: 16 },
  { M: 17, N: 35, K: 19, alpha: 0.875, tb: 1, tile: 16 },
  { M: 35, N: 17, K: 19, alpha: 1.0, tb: 0, tile: 16 },
  { M: 35, N: 17, K: 19, alpha: -0.375, tb: 1, tile: 16 },
  { M: 31, N: 65, K: 33, alpha: 1.0, tb: 0, tile: 16 },
  { M: 31, N: 65, K: 33, alpha: 1.125, tb: 1, tile: 16 },
  { M: 33, N: 65, K: 65, alpha: 1.0, tb: 0, tile: 8 },
  { M: 33, N: 65, K: 65, alpha: -0.625, tb: 1, tile: 8 },
  { M: 15, N: 17, K: 31, alpha: 1.0, tb: 0, tile: 8 },
  { M: 15, N: 17, K: 31, alpha: 0.375, tb: 1, tile: 8 },
];

const TARGETS = [
  { id: 'matmul_f16#main', file: 'matmul_f16.wgsl', entry: 'main', aType: 'f16', bType: 'f16', cType: 'f16', colsPerThread: 1, constants: (t) => ({ TILE_SIZE: t }) },
  { id: 'matmul_f16#main_vec4', file: 'matmul_f16.wgsl', entry: 'main_vec4', aType: 'f16', bType: 'f16', cType: 'f16', colsPerThread: 4, constants: (t) => ({ TILE_SIZE: t }) },
  { id: 'matmul_bf16w_f32a#main', file: 'matmul_bf16w_f32a.wgsl', entry: 'main', aType: 'f32', bType: 'bf16', cType: 'f32', colsPerThread: 1, constants: (t) => ({ TILE_SIZE: t }) },
  { id: 'matmul_compensated_f32#main(comp=1)', file: 'matmul_compensated_f32.wgsl', entry: 'main', aType: 'f32', bType: 'f32', cType: 'f32', colsPerThread: 1, constants: (t) => ({ TILE_SIZE: t, COMPENSATED_F32: 1 }) },
  { id: 'matmul_compensated_f32#main(comp=0)', file: 'matmul_compensated_f32.wgsl', entry: 'main', aType: 'f32', bType: 'f32', cType: 'f32', colsPerThread: 1, constants: (t) => ({ TILE_SIZE: t, COMPENSATED_F32: 0 }) },
];

const modules = new Map();
const summary = {};

try {
  for (const tgt of TARGETS) {
    if (!modules.has(tgt.file)) {
      const code = await fs.readFile(new URL(`../../src/gpu/kernels/${tgt.file}`, import.meta.url), 'utf8');
      modules.set(tgt.file, device.createShaderModule({ code }));
    }
    const mod = modules.get(tgt.file);
    const pipes = new Map();
    const getPipe = (tile) => {
      if (!pipes.has(tile)) {
        pipes.set(tile, device.createComputePipeline({
          layout: 'auto',
          compute: { module: mod, entryPoint: tgt.entry, constants: tgt.constants(tile) },
        }));
      }
      return pipes.get(tile);
    };

    let worstErr = 0;
    for (let ci = 0; ci < CASES.length; ci++) {
      const c = CASES[ci];
      const owned = [];
      try {
        const aRaw = Float32Array.from({ length: c.M * c.K }, (_, i) => Math.fround(Math.sin((i + 1) * 0.17 + ci) * 1.1));
        const bLen = c.tb ? c.N * c.K : c.K * c.N;
        const bRaw = Float32Array.from({ length: bLen }, (_, i) => Math.fround(Math.cos((i + 1) * 0.13 - ci) * 0.9));

        const aPacked = tgt.aType === 'f16' ? packF16(aRaw) : { u16: null, eff: aRaw };
        const bPacked = tgt.bType === 'f16' ? packF16(bRaw) : tgt.bType === 'bf16' ? packBF16(bRaw) : { eff: bRaw };

        const aBuf = makeBuf(tgt.aType === 'f16' ? aPacked.u16 : aRaw, owned);
        const bBuf = makeBuf(tgt.bType === 'f16' ? bPacked.u16 : tgt.bType === 'bf16' ? bPacked.u32 : bRaw, owned);
        const uBuf = makeUniform(c.M, c.N, c.K, c.alpha, c.tb, owned);
        const outCount = c.M * c.N;
        const isF16Out = tgt.cType === 'f16';
        const outBuf = makePoisonedOut(outCount, isF16Out, owned);

        const pipe = getPipe(c.tile);
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [uBuf, aBuf, bBuf, outBuf].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        const wgX = Math.ceil(c.M / c.tile) + 1;
        const wgY = Math.ceil(c.N / (c.tile * tgt.colsPerThread)) + 1;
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

        const ref = matmulCpuF64(aPacked.eff, bPacked.eff, c.M, c.N, c.K, c.alpha, c.tb === 1);
        const tol = isF16Out ? 2e-3 : 1e-4;
        for (let i = 0; i < outCount; i++) {
          assert.ok(Number.isFinite(got[i]), `${tgt.id} case ${ci}[${i}] non-finite`);
          const err = Math.abs(got[i] - ref[i]);
          assert.ok(err <= tol + tol * Math.abs(ref[i]), `${tgt.id} case ${ci}[${i}] got=${got[i]} want=${ref[i]} err=${err}`);
          if (err > worstErr) worstErr = err;
        }
      } finally {
        owned.forEach((b) => b.destroy());
      }
    }
    summary[tgt.id] = { cases: CASES.length, worstErr: Number(worstErr.toExponential(3)) };
  }

  assert.deepEqual(gpuErrors, [], `WebGPU validation errors: ${gpuErrors.join('; ')}`);
  console.log(JSON.stringify({ test: 'matmul-tiled-coalesced-gpu', passed: true, summary }));
} finally {
  destroyDevice();
  releaseNodeWebGPU();
}
