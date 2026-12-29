import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { readBuffer } from '../../src/memory/buffer-pool.js';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';

const shaderCode = await fs.readFile(
  new URL('../../src/gpu/kernels/fused_matmul_q4_prefill_tiled_f16.wgsl', import.meta.url),
  'utf8'
);

// 1. Static shader contract assertions (always run, even without GPU).
{
  assert.match(shaderCode, /@workgroup_size\(\s*WG_M\s*,\s*WG_N\s*,\s*1\s*\)/);
  assert.match(shaderCode, /const WG_M:\s*u32\s*=\s*16u;/);
  assert.match(shaderCode, /const WG_N:\s*u32\s*=\s*16u;/);
  assert.match(shaderCode, /const TILE_K:\s*u32\s*=\s*32u;/);
  assert.match(shaderCode, /const STRIDE:\s*u32\s*=\s*65u;/);
  assert.match(shaderCode, /@binding\(2\)\s*var<storage,\s*read>\s*B_q4k:\s*array<u32>;/);
  assert.match(shaderCode, /unpack4xU8/);
  // Workgroup storage budget: 32*65*4 (tileA) + 32*65*2 (tileB) + 64*4*4 (tileMeta) = 13,504 B < 16 KiB.
  const ldsBytes = 32 * 65 * 4 + 32 * 65 * 2 + 64 * 4 * 4;
  assert.equal(ldsBytes, 13504);
  assert.ok(ldsBytes < 16384);
  // Strictly guarded if-branched storage loads: never eager select(..., A[...] / B_q4k[...], ...).
  assert.doesNotMatch(shaderCode, /select\([^;]*\b(?:A|B_q4k)\[/);
}

const requireGpu = process.argv.includes('--require-gpu');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`matmul-q4k-prefill-tiled-gpu: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
const caps = getKernelCapabilities();
if (!caps?.hasF16) {
  assert(!requireGpu, 'shader-f16 is required for fused_matmul_q4_prefill_tiled_f16');
  console.log('matmul-q4k-prefill-tiled-gpu: skipped (no shader-f16)');
  destroyDevice();
  releaseNodeWebGPU();
  process.exit(0);
}

const gpuErrors = [];
device.addEventListener('uncapturederror', (event) => gpuErrors.push(event.error.message));

const QK_K = 256;
const BLOCK_U32S = 36;
const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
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

function makeUniform(M, N, K, alpha, numBlocksPerRow, owned) {
  const buf = new ArrayBuffer(32);
  const dv = new DataView(buf);
  dv.setUint32(0, M, true);
  dv.setUint32(4, N, true);
  dv.setUint32(8, K, true);
  dv.setFloat32(12, alpha, true);
  dv.setUint32(16, numBlocksPerRow, true);
  return makeBuf(new Uint8Array(buf), owned, UNIFORM);
}

function makePoisonedOut(count, owned) {
  const arr = new Uint16Array(Math.ceil((count + CANARY_COUNT) / 2) * 2);
  arr.fill(0x7e00, 0, count);
  arr.fill(CANARY_F16, count, count + CANARY_COUNT);
  return makeBuf(arr, owned);
}

function makeQ4KWeights(N, K, seed) {
  const numBlocks = Math.ceil(K / QK_K);
  const words = new Uint32Array(N * numBlocks * BLOCK_U32S);
  const dequantF16 = new Float32Array(N * K);
  let s = (seed * 2654435761 + 17) >>> 0;
  const nextByte = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s >>> 24) & 0xff;
  };
  for (let col = 0; col < N; col++) {
    for (let b = 0; b < numBlocks; b++) {
      const base = (col * numBlocks + b) * BLOCK_U32S;
      const dHalf = float32ToFloat16(0.01 + (nextByte() / 255) * 0.04);
      const dminHalf = float32ToFloat16(0.005 + (nextByte() / 255) * 0.02);
      words[base] = (dHalf & 0xffff) | ((dminHalf & 0xffff) << 16);
      const d = float16ToFloat32(dHalf);
      const dmin = float16ToFloat32(dminHalf);

      const scaleBytes = new Uint8Array(12);
      for (let i = 0; i < 12; i++) scaleBytes[i] = nextByte();
      for (let w = 0; w < 3; w++) {
        words[base + 1 + w] =
          scaleBytes[w * 4] |
          (scaleBytes[w * 4 + 1] << 8) |
          (scaleBytes[w * 4 + 2] << 16) |
          (scaleBytes[w * 4 + 3] << 24);
      }

      const qsBytes = new Uint8Array(128);
      for (let i = 0; i < 128; i++) qsBytes[i] = nextByte();
      for (let w = 0; w < 32; w++) {
        words[base + 4 + w] =
          qsBytes[w * 4] |
          (qsBytes[w * 4 + 1] << 8) |
          (qsBytes[w * 4 + 2] << 16) |
          (qsBytes[w * 4 + 3] << 24);
      }

      // Reference Q4_K dequantization matching shader f16 weight quantization semantics.
      for (let sb = 0; sb < 8; sb++) {
        let sc;
        let mn;
        if (sb < 4) {
          sc = scaleBytes[sb] & 63;
          mn = scaleBytes[sb + 4] & 63;
        } else {
          sc = (scaleBytes[sb + 4] & 0x0f) | ((scaleBytes[sb - 4] >> 6) << 4);
          mn = (scaleBytes[sb + 4] >> 4) | ((scaleBytes[sb] >> 6) << 4);
        }
        const scale = Math.fround(d * sc);
        const minVal = Math.fround(dmin * mn);
        const chunk = sb >> 1;
        const useUpper = (sb & 1) === 1;
        for (let i = 0; i < 32; i++) {
          const gk = b * QK_K + sb * 32 + i;
          if (gk >= K) continue;
          const byteVal = qsBytes[chunk * 32 + i];
          const q = useUpper ? (byteVal >> 4) & 0x0f : byteVal & 0x0f;
          const wF32 = Math.fround(Math.fround(scale * q) - minVal);
          dequantF16[col * K + gk] = float16ToFloat32(float32ToFloat16(wF32));
        }
      }
    }
  }
  return { words, numBlocks, dequantF16 };
}

function matmulCpuRef(a, bDequantF16, M, N, K, alpha) {
  const out = new Float64Array(M * N);
  for (let r = 0; r < M; r++) {
    for (let c = 0; c < N; c++) {
      let sum = 0;
      for (let k = 0; k < K; k++) {
        sum += a[r * K + k] * bDequantF16[c * K + k];
      }
      out[r * N + c] = float16ToFloat32(float32ToFloat16(Math.fround(sum * alpha)));
    }
  }
  return out;
}

const CASES = [
  { M: 1, N: 1, K: 256, alpha: 1.0 },
  { M: 1, N: 17, K: 300, alpha: 0.5 },
  { M: 16, N: 63, K: 256, alpha: 1.0 },
  { M: 17, N: 64, K: 300, alpha: 0.5 },
  { M: 63, N: 65, K: 256, alpha: 1.0 },
  { M: 64, N: 64, K: 512, alpha: 1.0 },
  { M: 65, N: 131, K: 300, alpha: 0.5 },
  { M: 131, N: 17, K: 512, alpha: 1.0 },
  { M: 131, N: 131, K: 256, alpha: 0.5 },
];

try {
  const mod = device.createShaderModule({ code: shaderCode });
  const pipe = device.createComputePipeline({
    layout: 'auto',
    compute: { module: mod, entryPoint: 'main' },
  });

  let worstErr = 0;
  for (let ci = 0; ci < CASES.length; ci++) {
    const c = CASES[ci];
    const owned = [];
    try {
      const a = Float32Array.from({ length: c.M * c.K }, (_, i) => Math.fround(Math.sin((i + 1) * 0.13 + ci) * 0.5));
      const { words, numBlocks, dequantF16 } = makeQ4KWeights(c.N, c.K, ci + 1);
      const uBuf = makeUniform(c.M, c.N, c.K, c.alpha, numBlocks, owned);
      const aBuf = makeBuf(a, owned);
      const bBuf = makeBuf(words, owned);
      const outCount = c.M * c.N;
      const outBuf = makePoisonedOut(outCount, owned);

      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: aBuf } },
          { binding: 2, resource: { buffer: bBuf } },
          { binding: 4, resource: { buffer: outBuf } },
        ],
      });
      const wgX = Math.ceil(c.N / 64) + 1;
      const wgY = Math.ceil(c.M / 64) + 1;
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(wgX, wgY, 1);
      pass.end();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();

      const readBytes = Math.ceil(((outCount + CANARY_COUNT) * 2) / 4) * 4;
      const raw = await readBuffer(outBuf, readBytes);
      const u16 = new Uint16Array(raw, 0, outCount + CANARY_COUNT);
      for (let i = 0; i < CANARY_COUNT; i++) {
        assert.equal(u16[outCount + i], CANARY_F16, `case ${ci} canary ${i} corrupted`);
      }

      const ref = matmulCpuRef(a, dequantF16, c.M, c.N, c.K, c.alpha);
      for (let i = 0; i < outCount; i++) {
        const got = float16ToFloat32(u16[i]);
        assert.ok(Number.isFinite(got), `case ${ci}[${i}] non-finite`);
        const err = Math.abs(got - ref[i]);
        assert.ok(err <= 2e-2 + 2e-3 * Math.abs(ref[i]), `case ${ci}[${i}] got=${got} want=${ref[i]} err=${err}`);
        if (err > worstErr) worstErr = err;
      }
    } finally {
      owned.forEach((b) => b.destroy());
    }
  }

  assert.deepEqual(gpuErrors, [], `WebGPU validation errors: ${gpuErrors.join('; ')}`);
  console.log(JSON.stringify({
    test: 'matmul-q4k-prefill-tiled-gpu',
    passed: true,
    cases: CASES.length,
    worstErr: Number(worstErr.toExponential(3)),
  }));
} finally {
  destroyDevice();
  releaseNodeWebGPU();
}
