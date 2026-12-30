import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { readBuffer } from '../../src/memory/buffer-pool.js';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';

const SHADER_SPECS = [
  {
    id: 'q4_fused_prefill_tiled_f16a',
    file: 'fused_matmul_q4_prefill_tiled_f16a.wgsl',
    outBinding: 4,
    inF16: true,
    outF16: true,
    tileK: 32,
    tileABytes: 2,
    tileBBytes: 2,
    expectedLdsBytes: 9344,
    inDeclRe: /@binding\(1\)\s*var<storage,\s*read>\s*A:\s*array<f16>;/,
    tileADeclRe: /var<workgroup>\s+tileA:\s*array<f16,\s*TILE_K\s*\*\s*STRIDE>;/,
    tileBDeclRe: /var<workgroup>\s+tileB:\s*array<f16,\s*TILE_K\s*\*\s*STRIDE>;/,
    outDeclRe: /@binding\(4\)\s*var<storage,\s*read_write>\s*C:\s*array<f16>;/,
  },
  {
    id: 'q4_fused_prefill_tiled_f16',
    file: 'fused_matmul_q4_prefill_tiled_f16.wgsl',
    outBinding: 4,
    inF16: false,
    outF16: true,
    tileK: 32,
    tileABytes: 4,
    tileBBytes: 2,
    expectedLdsBytes: 13504,
    inDeclRe: /@binding\(1\)\s*var<storage,\s*read>\s*A:\s*array<f32>;/,
    tileADeclRe: /var<workgroup>\s+tileA:\s*array<f32,\s*TILE_K\s*\*\s*STRIDE>;/,
    tileBDeclRe: /var<workgroup>\s+tileB:\s*array<f16,\s*TILE_K\s*\*\s*STRIDE>;/,
    outDeclRe: /@binding\(4\)\s*var<storage,\s*read_write>\s*C:\s*array<f16>;/,
  },
  {
    id: 'q4_fused_prefill_tiled',
    file: 'fused_matmul_q4_prefill_tiled.wgsl',
    outBinding: 3,
    inF16: false,
    outF16: false,
    tileK: 16,
    tileABytes: 4,
    tileBBytes: 4,
    expectedLdsBytes: 9344,
    inDeclRe: /@binding\(1\)\s*var<storage,\s*read>\s*A:\s*array<f32>;/,
    tileADeclRe: /var<workgroup>\s+tileA:\s*array<f32,\s*TILE_K\s*\*\s*STRIDE>;/,
    tileBDeclRe: /var<workgroup>\s+tileB:\s*array<f32,\s*TILE_K\s*\*\s*STRIDE>;/,
    outDeclRe: /@binding\(3\)\s*var<storage,\s*read_write>\s*C:\s*array<f32>;/,
  },
];

const shaderSources = new Map();

// 1. Static shader contract assertions for all three tiled Q4_K prefill shaders (always run).
for (const spec of SHADER_SPECS) {
  const code = await fs.readFile(new URL(`../../src/gpu/kernels/${spec.file}`, import.meta.url), 'utf8');
  shaderSources.set(spec.id, code);
  assert.match(code, /@workgroup_size\(\s*WG_M\s*,\s*WG_N\s*,\s*1\s*\)/);
  assert.match(code, /const WG_M:\s*u32\s*=\s*16u;/);
  assert.match(code, /const WG_N:\s*u32\s*=\s*16u;/);
  assert.match(code, new RegExp(`const TILE_K:\\s*u32\\s*=\\s*${spec.tileK}u;`));
  assert.match(code, /const STRIDE:\s*u32\s*=\s*65u;/);
  assert.match(code, spec.inDeclRe);
  assert.match(code, /@binding\(2\)\s*var<storage,\s*read>\s*B_q4k:\s*array<u32>;/);
  assert.match(code, spec.tileADeclRe);
  assert.match(code, spec.tileBDeclRe);
  assert.match(code, spec.outDeclRe);
  assert.match(code, /unpack4xU8/);
  const ldsBytes = spec.tileK * 65 * spec.tileABytes + spec.tileK * 65 * spec.tileBBytes + 64 * 4 * 4;
  assert.equal(ldsBytes, spec.expectedLdsBytes);
  assert.ok(ldsBytes < 16384);
  assert.doesNotMatch(code, /select\([^;]*\b(?:A|B_q4k)\[/);
}

const rtzScratchF32 = new Float32Array(1);
const rtzScratchU32 = new Uint32Array(rtzScratchF32.buffer);

function float32ToFloat16RTZ(value) {
  rtzScratchF32[0] = value;
  const f = rtzScratchU32[0];
  const sign = (f >>> 31) & 0x1;
  let exp = (f >>> 23) & 0xff;
  const frac = f & 0x7fffff;

  if (exp === 0xff) {
    return (sign << 15) | 0x7c00 | (frac ? 0x200 : 0);
  }
  if (exp === 0) {
    return sign << 15;
  }
  exp = exp - 127 + 15;
  if (exp >= 31) {
    return (sign << 15) | 0x7bff;
  }
  if (exp <= 0) {
    if (exp < -10) {
      return sign << 15;
    }
    const significand = frac | 0x800000;
    const shift = 14 - exp;
    return (sign << 15) | (significand >>> shift);
  }
  return (sign << 15) | (exp << 10) | (frac >>> 13);
}

// Positive and negative test values (above midpoint, below midpoint, even-LSB midpoint, odd-LSB midpoint)
// that uniquely separate IEEE RNE from RTZ and reject RU, RD, RNA, and RA.
const F16_ROUNDING_PROBE_INPUTS = new Float32Array([
  1.0 + 2 ** -11 + 2 ** -12,
  -(1.0 + 2 ** -11 + 2 ** -12),
  1.0 + 2 ** -12,
  -(1.0 + 2 ** -12),
  1.0 + 2 ** -11,
  1.0 + 2 ** -10 + 2 ** -11,
  -(1.0 + 2 ** -11),
  -(1.0 + 2 ** -10 + 2 ** -11),
]);
const F16_ROUNDING_EXPECTED_RNE = Uint16Array.from([0x3c01, 0xbc01, 0x3c00, 0xbc00, 0x3c00, 0x3c02, 0xbc00, 0xbc02]);
const F16_ROUNDING_EXPECTED_RTZ = Uint16Array.from([0x3c00, 0xbc00, 0x3c00, 0xbc00, 0x3c00, 0x3c01, 0xbc00, 0xbc01]);
assert.deepEqual(Uint16Array.from(F16_ROUNDING_PROBE_INPUTS, float32ToFloat16), F16_ROUNDING_EXPECTED_RNE);
assert.deepEqual(Uint16Array.from(F16_ROUNDING_PROBE_INPUTS, float32ToFloat16RTZ), F16_ROUNDING_EXPECTED_RTZ);

const F16_ROUNDING_PROBE_WGSL = `
enable f16;

@group(0) @binding(0) var<storage, read> input_f32: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> output_f16: array<vec4<f16>>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx < arrayLength(&input_f32)) {
    output_f16[idx] = vec4<f16>(input_f32[idx]);
  }
}
`;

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
  assert(!requireGpu, 'shader-f16 is required for Q4K prefill tiled shaders');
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

async function detectGpuF16RoundingMode() {
  const owned = [];
  try {
    const pipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: F16_ROUNDING_PROBE_WGSL }), entryPoint: 'main' },
    });
    const inBuf = makeBuf(F16_ROUNDING_PROBE_INPUTS, owned);
    const outBuf = makeBuf(new Uint16Array(F16_ROUNDING_PROBE_INPUTS.length).fill(0x7e00), owned);
    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: inBuf } },
        { binding: 1, resource: { buffer: outBuf } },
      ],
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(F16_ROUNDING_PROBE_INPUTS.length / 4, 1, 1);
    pass.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();

    const raw = await readBuffer(outBuf, F16_ROUNDING_PROBE_INPUTS.length * 2);
    const observed = new Uint16Array(raw, 0, F16_ROUNDING_PROBE_INPUTS.length);
    const matches = (expected) => expected.every((bits, i) => observed[i] === bits);
    if (matches(F16_ROUNDING_EXPECTED_RNE)) return 'rne';
    if (matches(F16_ROUNDING_EXPECTED_RTZ)) return 'rtz';
    const hex = Array.from(observed, (v) => `0x${v.toString(16).padStart(4, '0')}`).join(', ');
    throw new Error(`Unrecognized GPU f32->f16 rounding mode: observed [${hex}]`);
  } finally {
    owned.forEach((b) => b.destroy());
  }
}

function makeQ4KWeights(N, K, seed, deterministicHighBits = false, f32ToF16 = float32ToFloat16) {
  const numBlocks = Math.ceil(K / QK_K);
  const words = new Uint32Array(N * numBlocks * BLOCK_U32S);
  const dequantF16 = new Float32Array(N * K);
  const dequantF32 = new Float32Array(N * K);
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
      if (deterministicHighBits) {
        // Deterministically exercise all four high-bit patterns (00, 01, 10, 11) in bytes 0..7
        // and distinct low/high nibbles in bytes 8..11 for subblocks 4..7 HIGH_BITS decoding.
        const hiPatterns = [0x00, 0x40, 0x80, 0xc0];
        for (let i = 0; i < 4; i++) {
          scaleBytes[i] = hiPatterns[(i + col) & 3] | ((5 + i * 7 + col) & 0x3f);
          scaleBytes[4 + i] = hiPatterns[(i + 1 + col) & 3] | ((11 + i * 5 + col) & 0x3f);
          scaleBytes[8 + i] = (((3 + i * 3 + col) & 0x0f) << 4) | ((1 + i * 4 + col) & 0x0f);
        }
      } else {
        for (let i = 0; i < 12; i++) scaleBytes[i] = nextByte();
      }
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
          dequantF32[col * K + gk] = wF32;
          dequantF16[col * K + gk] = float16ToFloat32(f32ToF16(wF32));
        }
      }
    }
  }
  return { words, numBlocks, dequantF16, dequantF32 };
}

function matmulCpuRef(a, bDequant, M, N, K, alpha, outF16, f32ToF16 = float32ToFloat16) {
  const out = new Float64Array(M * N);
  for (let r = 0; r < M; r++) {
    for (let c = 0; c < N; c++) {
      let sum = 0;
      for (let k = 0; k < K; k++) {
        sum += a[r * K + k] * bDequant[c * K + k];
      }
      const scaled = Math.fround(sum * alpha);
      out[r * N + c] = outF16 ? float16ToFloat32(f32ToF16(scaled)) : scaled;
    }
  }
  return out;
}

const CASES = [
  { M: 1, N: 1, K: 256, alpha: 1.0 },
  { M: 1, N: 17, K: 300, alpha: 0.5 },
  { M: 16, N: 63, K: 37, alpha: 0.75 },
  { M: 16, N: 63, K: 256, alpha: 1.0, deterministicHighBits: true },
  { M: 17, N: 64, K: 300, alpha: 0.5 },
  { M: 63, N: 65, K: 256, alpha: 1.0 },
  { M: 64, N: 64, K: 512, alpha: 1.0 },
  { M: 65, N: 131, K: 300, alpha: 0.5, deterministicHighBits: true },
  { M: 131, N: 17, K: 512, alpha: 1.0 },
  { M: 131, N: 131, K: 256, alpha: 0.5 },
];

try {
  const f16RoundingMode = await detectGpuF16RoundingMode();
  const f32ToF16 = f16RoundingMode === 'rtz' ? float32ToFloat16RTZ : float32ToFloat16;

  const wideTileCode = await fs.readFile(
    new URL('../../src/gpu/kernels/fused_matmul_q4_widetile.wgsl', import.meta.url),
    'utf8'
  );
  const wideTilePipe = device.createComputePipeline({
    layout: 'auto',
    compute: { module: device.createShaderModule({ code: wideTileCode }), entryPoint: 'main' },
  });

  const summary = {};
  for (const spec of SHADER_SPECS) {
    const pipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: shaderSources.get(spec.id) }), entryPoint: 'main' },
    });

    let worstErr = 0;
    let worstVsWideTile = 0;
    for (let ci = 0; ci < CASES.length; ci++) {
      const c = CASES[ci];
      const owned = [];
      try {
        const aRaw = Float32Array.from({ length: c.M * c.K }, (_, i) => Math.fround(Math.sin((i + 1) * 0.13 + ci) * 0.5));
        const aF16Bits = spec.inF16 ? Uint16Array.from(aRaw, float32ToFloat16) : null;
        const a = aF16Bits ? Float32Array.from(aF16Bits, float16ToFloat32) : aRaw;
        const { words, numBlocks, dequantF16, dequantF32 } = makeQ4KWeights(
          c.N,
          c.K,
          ci + 1,
          Boolean(c.deterministicHighBits),
          f32ToF16
        );
        const uBuf = makeUniform(c.M, c.N, c.K, c.alpha, numBlocks, owned);
        const aBuf = makeBuf(aF16Bits ?? aRaw, owned);
        const bBuf = makeBuf(words, owned);
        const outCount = c.M * c.N;
        const outBuf = makePoisonedOut(outCount, spec.outF16, owned);

        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: aBuf } },
            { binding: 2, resource: { buffer: bBuf } },
            { binding: spec.outBinding, resource: { buffer: outBuf } },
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

        const readBytes = Math.ceil(((outCount + CANARY_COUNT) * (spec.outF16 ? 2 : 4)) / 4) * 4;
        const raw = await readBuffer(outBuf, readBytes);
        const got = spec.outF16
          ? Float32Array.from(new Uint16Array(raw, 0, outCount), float16ToFloat32)
          : new Float32Array(raw, 0, outCount);

        if (spec.outF16) {
          const tail = new Uint16Array(raw, 0, outCount + CANARY_COUNT);
          for (let i = 0; i < CANARY_COUNT; i++) {
            assert.equal(tail[outCount + i], CANARY_F16, `${spec.id} case ${ci} f16 canary ${i} corrupted`);
          }
        } else {
          const tail = new Float32Array(raw, outCount * 4, CANARY_COUNT);
          for (let i = 0; i < CANARY_COUNT; i++) {
            assert.equal(tail[i], CANARY_F32, `${spec.id} case ${ci} f32 canary ${i} corrupted`);
          }
        }

        const ref = matmulCpuRef(
          a,
          spec.outF16 ? dequantF16 : dequantF32,
          c.M,
          c.N,
          c.K,
          c.alpha,
          spec.outF16,
          f32ToF16
        );
        const tolAbs = spec.outF16 ? 2e-2 : 5e-4;
        const tolRel = spec.outF16 ? 2e-3 : 5e-5;
        for (let i = 0; i < outCount; i++) {
          assert.ok(Number.isFinite(got[i]), `${spec.id} case ${ci}[${i}] non-finite`);
          const err = Math.abs(got[i] - ref[i]);
          assert.ok(err <= tolAbs + tolRel * Math.abs(ref[i]), `${spec.id} case ${ci}[${i}] got=${got[i]} want=${ref[i]} err=${err}`);
          if (err > worstErr) worstErr = err;
        }

        // For the F32-out twin on 256-aligned K, also verify parity against WideTile F32.
        if (!spec.outF16 && c.K % QK_K === 0) {
          const wtOut = makePoisonedOut(outCount, false, owned);
          const wtBg = device.createBindGroup({
            layout: wideTilePipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: aBuf } },
              { binding: 2, resource: { buffer: bBuf } },
              { binding: 3, resource: { buffer: wtOut } },
            ],
          });
          const wtEnc = device.createCommandEncoder();
          const wtPass = wtEnc.beginComputePass();
          wtPass.setPipeline(wideTilePipe);
          wtPass.setBindGroup(0, wtBg);
          wtPass.dispatchWorkgroups(Math.ceil(c.N / 256), Math.ceil(c.M / 4), 1);
          wtPass.end();
          device.queue.submit([wtEnc.finish()]);
          await device.queue.onSubmittedWorkDone();

          const wtRaw = await readBuffer(wtOut, readBytes);
          const wtGot = new Float32Array(wtRaw, 0, outCount);
          for (let i = 0; i < outCount; i++) {
            const diff = Math.abs(got[i] - wtGot[i]);
            assert.ok(diff <= 5e-4 + 1e-4 * Math.abs(wtGot[i]), `${spec.id} vs widetile case ${ci}[${i}] got=${got[i]} wt=${wtGot[i]} diff=${diff}`);
            if (diff > worstVsWideTile) worstVsWideTile = diff;
          }
        }
      } finally {
        owned.forEach((b) => b.destroy());
      }
    }
    summary[spec.id] = {
      cases: CASES.length,
      worstErr: Number(worstErr.toExponential(3)),
      ...(spec.outF16 ? {} : { worstVsWideTileF32: Number(worstVsWideTile.toExponential(3)) }),
    };
  }

  assert.deepEqual(gpuErrors, [], `WebGPU validation errors: ${gpuErrors.join('; ')}`);
  console.log(JSON.stringify({ test: 'matmul-q4k-prefill-tiled-gpu', passed: true, f16RoundingMode, summary }));
} finally {
  destroyDevice();
  releaseNodeWebGPU();
}
