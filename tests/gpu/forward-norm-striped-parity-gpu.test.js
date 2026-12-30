import assert from 'node:assert/strict';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { detectGpuF16RoundingMode, resolveFloat32ToFloat16 } from '../helpers/gpu-f16-rounding.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { unifiedKernelWrapper } from '../../src/gpu/kernels/kernel-execution.js';
import { readBuffer } from '../../src/memory/buffer-pool.js';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';

const requireGpu = process.argv.includes('--require-gpu');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`forward-norm-striped-parity-gpu: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
const caps = getKernelCapabilities();
const gpuErrors = [];
device.addEventListener('uncapturederror', (event) => gpuErrors.push(event.error.message));

const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const CANARY_F32 = 1337.25;
const CANARY_U16 = float32ToFloat16(-77.5);
const CANARY_COUNT = 16;

function makeData(length, step, scale, phase = 0) {
  return Float32Array.from({ length }, (_, i) => Math.sin(i * step + phase + (i % 13) * 0.07) * scale);
}

function packF16(f32) {
  const u16 = new Uint16Array(Math.ceil(f32.length / 2) * 2);
  for (let i = 0; i < f32.length; i++) u16[i] = float32ToFloat16(f32[i]);
  return u16;
}

function makeBuf(data, owned) {
  const buf = device.createBuffer({ size: Math.max(16, data.byteLength), usage });
  device.queue.writeBuffer(buf, 0, data);
  owned.push(buf);
  return buf;
}

function makePoisonedF32(count, owned, tailCanary = CANARY_COUNT) {
  const arr = new Float32Array(count + tailCanary);
  arr.fill(Number.NaN, 0, count);
  arr.fill(CANARY_F32, count);
  return makeBuf(arr, owned);
}

function makePoisonedF16(count, owned, headCanary = 0, tailCanary = CANARY_COUNT) {
  const total = Math.ceil((headCanary + count + tailCanary) / 2) * 2;
  const arr = new Uint16Array(total);
  arr.fill(CANARY_U16);
  arr.fill(0x7e00, headCanary, headCanary + count);
  return makeBuf(arr, owned);
}

async function readF32(buf, count) {
  return new Float32Array(await readBuffer(buf, count * 4));
}

async function readU16(buf, count) {
  return new Uint16Array(await readBuffer(buf, Math.ceil(count / 2) * 4));
}

function assertF32Canary(actual, count, label) {
  for (let i = count; i < count + CANARY_COUNT; i++) {
    assert.equal(actual[i], CANARY_F32, `${label} tail canary corrupted at ${i}: ${actual[i]}`);
  }
}

function assertU16Canary(actual, headCanary, count, tailCanary, label) {
  for (let i = 0; i < headCanary; i++) {
    assert.equal(actual[i], CANARY_U16, `${label} head canary corrupted at ${i}: ${actual[i]}`);
  }
  for (let i = headCanary + count; i < headCanary + count + tailCanary; i++) {
    assert.equal(actual[i], CANARY_U16, `${label} tail canary corrupted at ${i}: ${actual[i]}`);
  }
}

function assertClose(actual, expected, count, absTol, relTol, label, offset = 0) {
  let maxAbs = 0;
  for (let i = 0; i < count; i++) {
    const got = actual[offset + i];
    const want = expected[i];
    assert.ok(Number.isFinite(got), `${label}[${i}] non-finite: ${got}`);
    const err = Math.abs(got - want);
    assert.ok(
      err <= absTol + relTol * Math.abs(want),
      `${label}[${i}] got=${got} want=${want} err=${err}`
    );
    if (err > maxAbs) maxAbs = err;
  }
  return maxAbs;
}

function assertF16Close(actualU16, expected, count, absTol, relTol, label, offset = 0, f32ToF16 = float32ToFloat16) {
  let maxAbs = 0;
  for (let i = 0; i < count; i++) {
    const got = float16ToFloat32(actualU16[offset + i]);
    const want = float16ToFloat32(f32ToF16(expected[i]));
    assert.ok(Number.isFinite(got), `${label}[${i}] non-finite f16`);
    const err = Math.abs(got - want);
    assert.ok(
      err <= absTol + relTol * Math.abs(want),
      `${label}[${i}] got=${got} want=${want} err=${err}`
    );
    if (err > maxAbs) maxAbs = err;
  }
  return maxAbs;
}

function weightBuf(raw, isF16, owned) {
  if (isF16) {
    const packed = packF16(raw);
    return {
      buf: makeBuf(packed, owned),
      eff: Float32Array.from(raw, (_, i) => float16ToFloat32(packed[i])),
    };
  }
  return { buf: makeBuf(raw, owned), eff: raw };
}

function layerNormCpuF64(x, w, b, numTokens, size, eps) {
  const out = new Float64Array(numTokens * size);
  for (let t = 0; t < numTokens; t++) {
    const base = t * size;
    let sum = 0;
    for (let i = 0; i < size; i++) sum += x[base + i];
    const mean = sum / size;
    let vsum = 0;
    for (let i = 0; i < size; i++) {
      const d = x[base + i] - mean;
      vsum += d * d;
    }
    const invStd = 1 / Math.sqrt(vsum / size + eps);
    for (let i = 0; i < size; i++) out[base + i] = ((x[base + i] - mean) * invStd) * w[i] + b[i];
  }
  return out;
}

function rmsNormRowF64(src, offset, size, w, eps, weightOffset) {
  let sumSq = 0;
  for (let i = 0; i < size; i++) sumSq += src[offset + i] * src[offset + i];
  const invRms = 1 / Math.sqrt(sumSq / size + eps);
  const out = new Float64Array(size);
  for (let i = 0; i < size; i++) out[i] = src[offset + i] * invRms * (weightOffset ? 1 + w[i] : w[i]);
  return { out, invRms };
}

const summary = {};

try {
  const f16RoundingMode = caps.hasF16 ? await detectGpuF16RoundingMode(device) : null;
  const gpuFloat32ToFloat16 = f16RoundingMode ? resolveFloat32ToFloat16(f16RoundingMode) : float32ToFloat16;

  // 1. layernorm.wgsl (f32) + layernorm_f16.wgsl (f16)
  summary.layernorm = { f32MaxAbs: 0, f16MaxAbs: 0, stressNearConstMaxAbs: 0 };
  const lnCases = [
    { size: 63, numTokens: 3, wg: 64, paramsF16: false },
    { size: 64, numTokens: 2, wg: 64, paramsF16: true },
    { size: 65, numTokens: 2, wg: 64, paramsF16: false },
    { size: 129, numTokens: 2, wg: 64, paramsF16: true },
    { size: 255, numTokens: 3, wg: 256, paramsF16: false },
    { size: 256, numTokens: 2, wg: 256, paramsF16: true },
    { size: 257, numTokens: 3, wg: 256, paramsF16: true },
    { size: 511, numTokens: 2, wg: 256, paramsF16: false },
    { size: 513, numTokens: 2, wg: 256, paramsF16: true },
    { size: 1024, numTokens: 2, wg: 256, paramsF16: false },
    { size: 4096, numTokens: 2, wg: 256, paramsF16: true },
  ];
  for (const c of lnCases) {
    const owned = [];
    try {
      const eps = 1e-5;
      const x = makeData(c.numTokens * c.size, 0.19, 3.0, 0.4);
      const wRaw = Float32Array.from({ length: c.size }, (_, i) => 1 + Math.sin(i * 0.13) * 0.3);
      const bRaw = makeData(c.size, 0.27, 0.5, 0.2);
      const w = weightBuf(wRaw, c.paramsF16, owned);
      const b = weightBuf(bRaw, c.paramsF16, owned);
      const outBuf = makePoisonedF32(x.length, owned);
      await unifiedKernelWrapper('layernorm', device, 'default', [makeBuf(x, owned), w.buf, b.buf, outBuf],
        { size: c.size, num_tokens: c.numTokens, eps, _pad: 0 },
        [c.numTokens, 1, 1], { WORKGROUP_SIZE: c.wg, PARAMS_IS_F16: c.paramsF16 });
      const got = await readF32(outBuf, x.length + CANARY_COUNT);
      assertF32Canary(got, x.length, `layernorm(${c.size})`);
      const err = assertClose(got, layerNormCpuF64(x, w.eff, b.eff, c.numTokens, c.size, eps), x.length, 2e-5, 2e-5, `layernorm(${c.size})`);
      summary.layernorm.f32MaxAbs = Math.max(summary.layernorm.f32MaxAbs, err);

      if (caps.hasF16 && c.size <= 1024) {
        const x16 = packF16(x);
        const xEff = Float32Array.from(x, (_, i) => float16ToFloat32(x16[i]));
        const out16 = makePoisonedF16(x.length, owned);
        await unifiedKernelWrapper('layernorm', device, 'default_f16', [makeBuf(x16, owned), w.buf, b.buf, out16],
          { size: c.size, num_tokens: c.numTokens, eps, _pad: 0 },
          [c.numTokens, 1, 1], { WORKGROUP_SIZE: c.wg, PARAMS_IS_F16: c.paramsF16 });
        const got16 = await readU16(out16, x.length + CANARY_COUNT);
        assertU16Canary(got16, 0, x.length, CANARY_COUNT, `layernorm_f16(${c.size})`);
        const err16 = assertF16Close(got16, layerNormCpuF64(xEff, w.eff, b.eff, c.numTokens, c.size, eps), x.length, 5e-3, 5e-3, `layernorm_f16(${c.size})`, 0, gpuFloat32ToFloat16);
        summary.layernorm.f16MaxAbs = Math.max(summary.layernorm.f16MaxAbs, err16);
      }
    } finally {
      owned.forEach((buf) => buf.destroy());
    }
  }

  // LayerNorm numerical stress rows: near-constant common offset (width=1024), zero, tiny, large, high-offset.
  {
    const owned = [];
    try {
      const size = 1024, eps = 1e-5;
      const rows = [
        Float32Array.from({ length: size }, (_, i) => Math.fround(8 + 0.01 * (((i * 17) % 31) - 15) / 15)),
        new Float32Array(size),
        Float32Array.from({ length: size }, (_, i) => Math.fround(1e-4 * Math.sin(i))),
        Float32Array.from({ length: size }, (_, i) => Math.fround(1e4 * Math.sin(i))),
        Float32Array.from({ length: size }, (_, i) => Math.fround(1000 + 0.01 * (((i * 17) % 31) - 15) / 15)),
      ];
      const x = new Float32Array(rows.length * size);
      rows.forEach((r, idx) => x.set(r, idx * size));
      const w = new Float32Array(size).fill(1);
      const b = new Float32Array(size).fill(0);
      const outBuf = makePoisonedF32(x.length, owned);
      await unifiedKernelWrapper('layernorm', device, 'default', [makeBuf(x, owned), makeBuf(w, owned), makeBuf(b, owned), outBuf],
        { size, num_tokens: rows.length, eps, _pad: 0 }, [rows.length, 1, 1], { WORKGROUP_SIZE: 256, PARAMS_IS_F16: false });
      const got = await readF32(outBuf, x.length + CANARY_COUNT);
      assertF32Canary(got, x.length, 'layernorm-stress');
      const ref = layerNormCpuF64(x, w, b, rows.length, size, eps);
      summary.layernorm.stressNearConstMaxAbs = assertClose(got, ref, size, 2e-4, 2e-4, 'layernorm-near-const-8');
      assertClose(got, ref.subarray(size, size * 2), size, 0, 0, 'layernorm-zero', size);
      assertClose(got, ref.subarray(size * 2, size * 3), size, 1e-6, 1e-5, 'layernorm-tiny', size * 2);
      assertClose(got, ref.subarray(size * 3, size * 4), size, 1e-5, 1e-5, 'layernorm-large', size * 3);
      assertClose(got, ref.subarray(size * 4, size * 5), size, 5e-3, 5e-3, 'layernorm-near-const-1000', size * 4);
    } finally {
      owned.forEach((buf) => buf.destroy());
    }
  }

  // 2. rmsnorm_pair.wgsl (main + main_subgroup)
  summary.rmsnorm_pair = { defaultMaxAbs: 0, subgroupMaxAbs: 0 };
  const pairVariants = caps.hasSubgroups ? ['default', 'subgroup'] : ['default'];
  const pairCases = [
    { size: 63, numTokens: 5, stride: 2, wg: 64, residual: true, offset: false, postF16: true, preF16: false },
    { size: 65, numTokens: 3, stride: 2, wg: 64, residual: false, offset: true, postF16: false, preF16: true },
    { size: 255, numTokens: 5, stride: 2, wg: 256, residual: true, offset: true, postF16: true, preF16: true },
    { size: 256, numTokens: 2, stride: 2, wg: 256, residual: false, offset: false, postF16: false, preF16: false },
    { size: 257, numTokens: 5, stride: 2, wg: 256, residual: true, offset: false, postF16: false, preF16: true },
    { size: 513, numTokens: 3, stride: 2, wg: 256, residual: true, offset: true, postF16: true, preF16: false },
    { size: 4607, numTokens: 2, stride: 2, wg: 256, residual: true, offset: true, postF16: true, preF16: true },
    { size: 4608, numTokens: 2, stride: 2, wg: 256, residual: false, offset: false, postF16: false, preF16: true },
  ];
  for (const variant of pairVariants) {
    for (const c of pairCases) {
      const owned = [];
      try {
        const eps = 1e-6;
        const x = makeData(c.numTokens * c.size, 0.21, 2.5, 0.3);
        const res = makeData(c.numTokens * c.size, 0.17, 1.5, 0.7);
        const postW = weightBuf(Float32Array.from({ length: c.size }, (_, i) => (c.offset ? 0 : 1) + Math.sin(i * 0.11) * 0.3), c.postF16, owned);
        const preW = weightBuf(Float32Array.from({ length: c.size }, (_, i) => (c.offset ? 0 : 1) + Math.cos(i * 0.09) * 0.3), c.preF16, owned);
        const postOut = makePoisonedF32(x.length, owned);
        const preOut = makePoisonedF32(x.length, owned);
        const wgY = Math.ceil(c.numTokens / c.stride);
        await unifiedKernelWrapper('rmsnorm_pair', device, variant,
          [makeBuf(x, owned), makeBuf(res, owned), postW.buf, preW.buf, postOut, preOut],
          { size: c.size, num_tokens: c.numTokens, eps, has_residual: c.residual ? 1 : 0, token_stride: c.stride, _pad0: 0, _pad1: 0, _pad2: 0 },
          [c.stride, wgY, 1],
          { WORKGROUP_SIZE: c.wg, RMS_NORM_OFFSET: c.offset, POST_WEIGHT_IS_F16: c.postF16, PRE_WEIGHT_IS_F16: c.preF16 });
        const expPost = new Float64Array(x.length);
        const expPre = new Float64Array(x.length);
        for (let t = 0; t < c.numTokens; t++) {
          const base = t * c.size;
          const p1 = rmsNormRowF64(x, base, c.size, postW.eff, eps, c.offset).out;
          for (let i = 0; i < c.size; i++) expPost[base + i] = c.residual ? p1[i] + res[base + i] : p1[i];
          const p2 = rmsNormRowF64(expPost, base, c.size, preW.eff, eps, c.offset).out;
          expPre.set(p2, base);
        }
        const gotPost = await readF32(postOut, x.length + CANARY_COUNT);
        const gotPre = await readF32(preOut, x.length + CANARY_COUNT);
        assertF32Canary(gotPost, x.length, `rmsnorm_pair(${variant},${c.size}).post`);
        assertF32Canary(gotPre, x.length, `rmsnorm_pair(${variant},${c.size}).pre`);
        const e1 = assertClose(gotPost, expPost, x.length, 3e-5, 2e-5, `rmsnorm_pair(${variant},${c.size}).post`);
        const e2 = assertClose(gotPre, expPre, x.length, 3e-5, 2e-5, `rmsnorm_pair(${variant},${c.size}).pre`);
        const key = variant === 'subgroup' ? 'subgroupMaxAbs' : 'defaultMaxAbs';
        summary.rmsnorm_pair[key] = Math.max(summary.rmsnorm_pair[key], e1, e2);
      } finally {
        owned.forEach((buf) => buf.destroy());
      }
    }
  }

  // 3. residual_rmsnorm_pair.wgsl
  if (caps.hasSubgroups) {
    summary.residual_rmsnorm_pair = { maxAbs: 0 };
    const resCases = [
      { size: 63, numTokens: 5, stride: 2, wg: 64, offset: false, f16: true, scale: 0.375 },
      { size: 255, numTokens: 5, stride: 2, wg: 256, offset: true, f16: false, scale: 1.25 },
      { size: 256, numTokens: 2, stride: 2, wg: 256, offset: false, f16: true, scale: 1.0 },
      { size: 257, numTokens: 3, stride: 2, wg: 256, offset: true, f16: true, scale: 0.5 },
      { size: 513, numTokens: 3, stride: 2, wg: 256, offset: false, f16: false, scale: 1.75 },
      { size: 4607, numTokens: 2, stride: 2, wg: 256, offset: true, f16: true, scale: 0.75 },
      { size: 4608, numTokens: 2, stride: 2, wg: 256, offset: false, f16: false, scale: 1.125 },
    ];
    for (const c of resCases) {
      const owned = [];
      try {
        const eps = 1e-6;
        const x = makeData(c.numTokens * c.size, 0.23, 2.0, 0.2);
        const res = makeData(c.numTokens * c.size, 0.13, 1.5, 0.5);
        const w = weightBuf(Float32Array.from({ length: c.size }, (_, i) => (c.offset ? 0 : 1) + Math.sin(i * 0.15) * 0.25), c.f16, owned);
        const resOut = makePoisonedF32(x.length, owned);
        const normOut = makePoisonedF32(x.length, owned);
        const wgY = Math.ceil(c.numTokens / c.stride);
        await unifiedKernelWrapper('residual_rmsnorm_pair', device, 'subgroup',
          [makeBuf(x, owned), makeBuf(res, owned), w.buf, resOut, normOut],
          { size: c.size, num_tokens: c.numTokens, eps, output_scale: c.scale, token_stride: c.stride, _pad0: 0, _pad1: 0, _pad2: 0 },
          [c.stride, wgY, 1],
          { WORKGROUP_SIZE: c.wg, RMS_NORM_OFFSET: c.offset, NORM_WEIGHT_IS_F16: c.f16 });
        const expRes = new Float64Array(x.length);
        const expNorm = new Float64Array(x.length);
        for (let t = 0; t < c.numTokens; t++) {
          const base = t * c.size;
          for (let i = 0; i < c.size; i++) expRes[base + i] = (x[base + i] + res[base + i]) * c.scale;
          expNorm.set(rmsNormRowF64(expRes, base, c.size, w.eff, eps, c.offset).out, base);
        }
        const gotRes = await readF32(resOut, x.length + CANARY_COUNT);
        const gotNorm = await readF32(normOut, x.length + CANARY_COUNT);
        assertF32Canary(gotRes, x.length, `residual_rmsnorm_pair(${c.size}).res`);
        assertF32Canary(gotNorm, x.length, `residual_rmsnorm_pair(${c.size}).norm`);
        const e1 = assertClose(gotRes, expRes, x.length, 1e-5, 1e-5, `residual_rmsnorm_pair(${c.size}).res`);
        const e2 = assertClose(gotNorm, expNorm, x.length, 3e-5, 2e-5, `residual_rmsnorm_pair(${c.size}).norm`);
        summary.residual_rmsnorm_pair.maxAbs = Math.max(summary.residual_rmsnorm_pair.maxAbs, e1, e2);
      } finally {
        owned.forEach((buf) => buf.destroy());
      }
    }
  }

  // 4. rmsnorm_qk.wgsl (f32 uniform-barrier compensated) + rmsnorm_qk_f16.wgsl (f16)
  summary.rmsnorm_qk = { f32MaxAbs: 0, f16MaxAbs: 0 };
  const qkCases = [
    { headDim: 63, qRows: 5, kRows: 2, stride: 3, wg: 64, qF16: true, kF16: false, offset: false },
    { headDim: 65, qRows: 4, kRows: 3, stride: 3, wg: 64, qF16: false, kF16: true, offset: true },
    { headDim: 128, qRows: 4, kRows: 2, stride: 4, wg: 128, qF16: true, kF16: true, offset: false },
    { headDim: 255, qRows: 5, kRows: 2, stride: 3, wg: 256, qF16: true, kF16: false, offset: true },
    { headDim: 256, qRows: 3, kRows: 2, stride: 3, wg: 256, qF16: false, kF16: true, offset: false },
    { headDim: 257, qRows: 4, kRows: 3, stride: 3, wg: 256, qF16: false, kF16: false, offset: true },
    { headDim: 513, qRows: 3, kRows: 2, stride: 3, wg: 256, qF16: true, kF16: true, offset: false },
  ];
  for (const c of qkCases) {
    const owned = [];
    try {
      const eps = 1e-6;
      const q = makeData(c.qRows * c.headDim, 0.29, 3.0, 0.1);
      const k = makeData(c.kRows * c.headDim, 0.17, 2.0, 0.8);
      // Include zero, tiny, large (400), and near-f16-max (60000) finite rows in Q/K.
      if (c.qRows >= 3) {
        q.fill(0, 0, c.headDim);
        for (let i = 0; i < c.headDim; i++) q[c.headDim + i] = Math.fround(1e-3 * Math.sin(i + 1));
        for (let i = 0; i < c.headDim; i++) q[2 * c.headDim + i] = Math.fround(400 * Math.cos(i + 1));
      }
      if (c.qRows >= 4) {
        for (let i = 0; i < c.headDim; i++) q[3 * c.headDim + i] = Math.fround(60000 * Math.sin(i * 0.37 + 0.5));
      }
      const qw = weightBuf(Float32Array.from({ length: c.headDim }, (_, i) => (c.offset ? 0 : 1) + Math.sin(i * 0.11) * 0.3), c.qF16, owned);
      const kw = weightBuf(Float32Array.from({ length: c.headDim }, (_, i) => (c.offset ? 0 : 1) + Math.cos(i * 0.13) * 0.3), c.kF16, owned);
      const qOut = makePoisonedF32(q.length, owned);
      const kOut = makePoisonedF32(k.length, owned);
      const wgY = Math.ceil((c.qRows + c.kRows) / c.stride);
      await unifiedKernelWrapper('rmsnorm_qk', device, 'default',
        [makeBuf(q, owned), qw.buf, qOut, makeBuf(k, owned), kw.buf, kOut],
        { q_rows: c.qRows, k_rows: c.kRows, head_dim: c.headDim, row_stride: c.stride, eps, _pad0: 0, _pad1: 0, _pad2: 0 },
        [c.stride, wgY, 1],
        { WORKGROUP_SIZE: c.wg, RMS_NORM_OFFSET: c.offset, Q_WEIGHT_IS_F16: c.qF16, K_WEIGHT_IS_F16: c.kF16 });
      const expQ = new Float64Array(q.length);
      const expK = new Float64Array(k.length);
      for (let r = 0; r < c.qRows; r++) expQ.set(rmsNormRowF64(q, r * c.headDim, c.headDim, qw.eff, eps, c.offset).out, r * c.headDim);
      for (let r = 0; r < c.kRows; r++) expK.set(rmsNormRowF64(k, r * c.headDim, c.headDim, kw.eff, eps, c.offset).out, r * c.headDim);
      const gotQ = await readF32(qOut, q.length + CANARY_COUNT);
      const gotK = await readF32(kOut, k.length + CANARY_COUNT);
      assertF32Canary(gotQ, q.length, `rmsnorm_qk(${c.headDim}).q`);
      assertF32Canary(gotK, k.length, `rmsnorm_qk(${c.headDim}).k`);
      const eq = assertClose(gotQ, expQ, q.length, 5e-6, 5e-6, `rmsnorm_qk(${c.headDim}).q`);
      const ek = assertClose(gotK, expK, k.length, 5e-6, 5e-6, `rmsnorm_qk(${c.headDim}).k`);
      summary.rmsnorm_qk.f32MaxAbs = Math.max(summary.rmsnorm_qk.f32MaxAbs, eq, ek);

      if (caps.hasF16) {
        const q16 = packF16(q);
        const k16 = packF16(k);
        const qEff = Float32Array.from(q, (_, i) => float16ToFloat32(q16[i]));
        const kEff = Float32Array.from(k, (_, i) => float16ToFloat32(k16[i]));
        const qOut16 = makePoisonedF16(q.length, owned);
        const kOut16 = makePoisonedF16(k.length, owned);
        await unifiedKernelWrapper('rmsnorm_qk', device, 'default_f16',
          [makeBuf(q16, owned), qw.buf, qOut16, makeBuf(k16, owned), kw.buf, kOut16],
          { q_rows: c.qRows, k_rows: c.kRows, head_dim: c.headDim, row_stride: c.stride, eps, _pad0: 0, _pad1: 0, _pad2: 0 },
          [c.stride, wgY, 1],
          { WORKGROUP_SIZE: c.wg, RMS_NORM_OFFSET: c.offset, Q_WEIGHT_IS_F16: c.qF16, K_WEIGHT_IS_F16: c.kF16 });
        const expQ16 = new Float64Array(q.length);
        const expK16 = new Float64Array(k.length);
        for (let r = 0; r < c.qRows; r++) expQ16.set(rmsNormRowF64(qEff, r * c.headDim, c.headDim, qw.eff, eps, c.offset).out, r * c.headDim);
        for (let r = 0; r < c.kRows; r++) expK16.set(rmsNormRowF64(kEff, r * c.headDim, c.headDim, kw.eff, eps, c.offset).out, r * c.headDim);
        const gotQ16 = await readU16(qOut16, q.length + CANARY_COUNT);
        const gotK16 = await readU16(kOut16, k.length + CANARY_COUNT);
        assertU16Canary(gotQ16, 0, q.length, CANARY_COUNT, `rmsnorm_qk_f16(${c.headDim}).q`);
        assertU16Canary(gotK16, 0, k.length, CANARY_COUNT, `rmsnorm_qk_f16(${c.headDim}).k`);
        const eq16 = assertF16Close(gotQ16, expQ16, q.length, 2e-3, 2e-3, `rmsnorm_qk_f16(${c.headDim}).q`, 0, gpuFloat32ToFloat16);
        const ek16 = assertF16Close(gotK16, expK16, k.length, 2e-3, 2e-3, `rmsnorm_qk_f16(${c.headDim}).k`, 0, gpuFloat32ToFloat16);
        summary.rmsnorm_qk.f16MaxAbs = Math.max(summary.rmsnorm_qk.f16MaxAbs, eq16, ek16);
      }
    } finally {
      owned.forEach((buf) => buf.destroy());
    }
  }

  // 5. rmsnorm_stats.wgsl (workgroup) + rmsnorm_stats_subgroups.wgsl (subgroups)
  summary.rmsnorm_stats = { workgroupMaxAbs: 0, subgroupsMaxAbs: 0 };
  const statsVariants = caps.hasSubgroups ? ['workgroup', 'subgroups'] : ['workgroup'];
  const statsCases = [
    { size: 63, numTokens: 5, stride: 2, wg: 64 },
    { size: 65, numTokens: 3, stride: 2, wg: 64 },
    { size: 255, numTokens: 5, stride: 2, wg: 256 },
    { size: 256, numTokens: 2, stride: 2, wg: 256 },
    { size: 257, numTokens: 5, stride: 2, wg: 256 },
    { size: 513, numTokens: 3, stride: 2, wg: 256 },
    { size: 2048, numTokens: 3, stride: 2, wg: 256 },
  ];
  for (const variant of statsVariants) {
    for (const c of statsCases) {
      const owned = [];
      try {
        const eps = 1e-6;
        const x = makeData(c.numTokens * c.size, 0.17, 2.5, 0.4);
        const res = makeData(c.numTokens * c.size, 0.23, 1.8, 0.9);
        const preOut = makePoisonedF32(x.length, owned);
        const invOut = makePoisonedF32(c.numTokens, owned);
        const wgY = Math.ceil(c.numTokens / c.stride);
        await unifiedKernelWrapper('rmsnorm_stats', device, variant,
          [makeBuf(x, owned), makeBuf(res, owned), preOut, invOut],
          { hidden_size: c.size, num_tokens: c.numTokens, eps, token_stride: c.stride },
          [c.stride, wgY, 1], { WORKGROUP_SIZE: c.wg });
        const expPre = Float32Array.from(x, (v, i) => Math.fround(v + res[i]));
        const expInv = new Float64Array(c.numTokens);
        for (let t = 0; t < c.numTokens; t++) {
          let sumSq = 0;
          for (let i = 0; i < c.size; i++) { const v = expPre[t * c.size + i]; sumSq += v * v; }
          expInv[t] = 1 / Math.sqrt(sumSq / c.size + eps);
        }
        const gotPre = await readF32(preOut, x.length + CANARY_COUNT);
        const gotInv = await readF32(invOut, c.numTokens + CANARY_COUNT);
        assertF32Canary(gotPre, x.length, `rmsnorm_stats(${variant},${c.size}).prenorm`);
        assertF32Canary(gotInv, c.numTokens, `rmsnorm_stats(${variant},${c.size}).inv`);
        for (let i = 0; i < x.length; i++) {
          assert.equal(gotPre[i], expPre[i], `rmsnorm_stats(${variant},${c.size}).prenorm[${i}]`);
        }
        const err = assertClose(gotInv, expInv, c.numTokens, 1e-5, 1e-5, `rmsnorm_stats(${variant},${c.size}).inv`);
        const key = variant === 'subgroups' ? 'subgroupsMaxAbs' : 'workgroupMaxAbs';
        summary.rmsnorm_stats[key] = Math.max(summary.rmsnorm_stats[key], err);
      } finally {
        owned.forEach((buf) => buf.destroy());
      }
    }
  }

  // 6. split_qkv_rmsnorm_qk.wgsl
  summary.split_qkv_rmsnorm_qk = { maxAbs: 0 };
  const splitCases = [
    { numTokens: 3, numHeads: 4, numKVHeads: 2, headDim: 63, wg: 64, stride: 3, qF16: true, kF16: false, offset: false },
    { numTokens: 2, numHeads: 4, numKVHeads: 2, headDim: 65, wg: 64, stride: 3, qF16: false, kF16: true, offset: true },
    { numTokens: 2, numHeads: 4, numKVHeads: 2, headDim: 255, wg: 256, stride: 3, qF16: true, kF16: true, offset: false },
    { numTokens: 2, numHeads: 4, numKVHeads: 2, headDim: 257, wg: 256, stride: 3, qF16: false, kF16: false, offset: true },
    { numTokens: 2, numHeads: 2, numKVHeads: 1, headDim: 513, wg: 256, stride: 3, qF16: true, kF16: false, offset: true },
  ];
  for (const c of splitCases) {
    const owned = [];
    try {
      const eps = 1e-6;
      const qSize = c.numHeads * c.headDim, kSize = c.numKVHeads * c.headDim, vSize = kSize;
      const qkvSize = qSize + kSize + vSize;
      const qkv = makeData(c.numTokens * qkvSize, 0.19, 2.4, 0.3);
      const qw = weightBuf(Float32Array.from({ length: c.headDim }, (_, i) => (c.offset ? 0 : 1) + Math.sin(i * 0.09) * 0.3), c.qF16, owned);
      const kw = weightBuf(Float32Array.from({ length: c.headDim }, (_, i) => (c.offset ? 0 : 1) + Math.cos(i * 0.11) * 0.3), c.kF16, owned);
      const qRows = c.numTokens * c.numHeads, kRows = c.numTokens * c.numKVHeads, qkRows = qRows + kRows;
      const totalV = c.numTokens * vSize;
      const totalWgs = qkRows + Math.ceil(totalV / c.wg);
      const wgY = Math.ceil(totalWgs / c.stride);
      const qOut = makePoisonedF32(qRows * c.headDim, owned);
      const kOut = makePoisonedF32(kRows * c.headDim, owned);
      const vOut = makePoisonedF32(totalV, owned);
      await unifiedKernelWrapper('split_qkv_rmsnorm_qk', device, 'default',
        [makeBuf(qkv, owned), qw.buf, kw.buf, qOut, kOut, vOut],
        { num_tokens: c.numTokens, q_size: qSize, k_size: kSize, v_size: vSize, num_heads: c.numHeads, num_kv_heads: c.numKVHeads, head_dim: c.headDim, workgroup_stride: c.stride, qk_rows: qkRows, total_v: totalV, eps, _pad0: 0 },
        [c.stride, wgY, 1],
        { WORKGROUP_SIZE: c.wg, RMS_NORM_OFFSET: c.offset, Q_WEIGHT_IS_F16: c.qF16, K_WEIGHT_IS_F16: c.kF16 });
      const expQ = new Float64Array(qRows * c.headDim);
      const expK = new Float64Array(kRows * c.headDim);
      const expV = new Float32Array(totalV);
      for (let t = 0; t < c.numTokens; t++) {
        for (let h = 0; h < c.numHeads; h++) {
          expQ.set(rmsNormRowF64(qkv, t * qkvSize + h * c.headDim, c.headDim, qw.eff, eps, c.offset).out, (t * c.numHeads + h) * c.headDim);
        }
        for (let h = 0; h < c.numKVHeads; h++) {
          expK.set(rmsNormRowF64(qkv, t * qkvSize + qSize + h * c.headDim, c.headDim, kw.eff, eps, c.offset).out, (t * c.numKVHeads + h) * c.headDim);
        }
        expV.set(qkv.subarray(t * qkvSize + qSize + kSize, (t + 1) * qkvSize), t * vSize);
      }
      const gotQ = await readF32(qOut, qRows * c.headDim + CANARY_COUNT);
      const gotK = await readF32(kOut, kRows * c.headDim + CANARY_COUNT);
      const gotV = await readF32(vOut, totalV + CANARY_COUNT);
      assertF32Canary(gotQ, qRows * c.headDim, `split_qkv(${c.headDim}).q`);
      assertF32Canary(gotK, kRows * c.headDim, `split_qkv(${c.headDim}).k`);
      assertF32Canary(gotV, totalV, `split_qkv(${c.headDim}).v`);
      for (let i = 0; i < totalV; i++) assert.equal(gotV[i], expV[i], `split_qkv(${c.headDim}).v[${i}]`);
      const eq = assertClose(gotQ, expQ, qRows * c.headDim, 2e-5, 2e-5, `split_qkv(${c.headDim}).q`);
      const ek = assertClose(gotK, expK, kRows * c.headDim, 2e-5, 2e-5, `split_qkv(${c.headDim}).k`);
      summary.split_qkv_rmsnorm_qk.maxAbs = Math.max(summary.split_qkv_rmsnorm_qk.maxAbs, eq, ek);
    } finally {
      owned.forEach((buf) => buf.destroy());
    }
  }

  // 7. split_qkv_rmsnorm_rope_qk.wgsl + split_qkv_rmsnorm_rope_qk_f16kv_cache.wgsl
  summary.split_qkv_rmsnorm_rope_qk = { f32MaxAbs: 0, f16KvMaxAbs: 0 };
  const ropeCases = [
    // WG=64 override with half_rotary=96 > WG=64, partial rotation, interleaved=0 & 1, nonzero start_pos & kv_dst_offset
    { numTokens: 3, numHeads: 4, numKVHeads: 2, headDim: 256, rotaryDim: 192, wg: 64, stride: 3, startPos: 7, kvDstOffset: 137, interleaved: 0, qF16: true, kF16: false, offset: true },
    { numTokens: 3, numHeads: 4, numKVHeads: 2, headDim: 256, rotaryDim: 192, wg: 64, stride: 3, startPos: 5, kvDstOffset: 91, interleaved: 1, qF16: false, kF16: true, offset: false },
    // Default WG=256 with half_rotary=288 > WG=256 and partial rotation (576 < 640)
    { numTokens: 2, numHeads: 3, numKVHeads: 1, headDim: 640, rotaryDim: 576, wg: 256, stride: 3, startPos: 11, kvDstOffset: 259, interleaved: 0, qF16: true, kF16: true, offset: false },
    { numTokens: 2, numHeads: 3, numKVHeads: 1, headDim: 640, rotaryDim: 576, wg: 256, stride: 3, startPos: 13, kvDstOffset: 63, interleaved: 1, qF16: false, kF16: false, offset: true },
    // Full rotation (rotaryDim == headDim) with headDim > WG and non-multiple V tail
    { numTokens: 2, numHeads: 4, numKVHeads: 2, headDim: 320, rotaryDim: 320, wg: 256, stride: 3, startPos: 3, kvDstOffset: 47, interleaved: 0, qF16: true, kF16: false, offset: false },
  ];
  for (const c of ropeCases) {
    const owned = [];
    try {
      const eps = 1e-6;
      const qSize = c.numHeads * c.headDim, kSize = c.numKVHeads * c.headDim, vSize = kSize;
      const qkvSize = qSize + kSize + vSize;
      const halfDim = c.rotaryDim / 2;
      const qkv = makeData(c.numTokens * qkvSize, 0.13, 2.2, 0.5);
      const qw = weightBuf(Float32Array.from({ length: c.headDim }, (_, i) => (c.offset ? 0 : 1) + Math.sin(i * 0.07) * 0.25), c.qF16, owned);
      const kw = weightBuf(Float32Array.from({ length: c.headDim }, (_, i) => (c.offset ? 0 : 1) + Math.cos(i * 0.08) * 0.25), c.kF16, owned);
      const freqLen = (c.startPos + c.numTokens) * halfDim;
      const freqsCos = Float32Array.from({ length: freqLen }, (_, i) => Math.cos(i * 0.031 + 0.2));
      const freqsSin = Float32Array.from({ length: freqLen }, (_, i) => Math.sin(i * 0.031 + 0.2));
      const qRows = c.numTokens * c.numHeads, kRows = c.numTokens * c.numKVHeads, qkRows = qRows + kRows;
      const totalV = c.numTokens * vSize;
      const totalWgs = qkRows + Math.ceil(totalV / c.wg);
      const wgY = Math.ceil(totalWgs / c.stride);

      const expQ = new Float64Array(qRows * c.headDim);
      const expK = new Float64Array(kRows * c.headDim);
      const expV = new Float32Array(totalV);
      const applyRoPE = (normed, token) => {
        const out = Float64Array.from(normed);
        for (let p = 0; p < halfDim; p++) {
          const i0 = c.interleaved ? p * 2 : p;
          const i1 = c.interleaved ? p * 2 + 1 : p + halfDim;
          const fi = (c.startPos + token) * halfDim + p;
          const x0 = normed[i0], x1 = normed[i1], co = freqsCos[fi], si = freqsSin[fi];
          out[i0] = x0 * co - x1 * si;
          out[i1] = x0 * si + x1 * co;
        }
        return out;
      };
      for (let t = 0; t < c.numTokens; t++) {
        for (let h = 0; h < c.numHeads; h++) {
          const n = rmsNormRowF64(qkv, t * qkvSize + h * c.headDim, c.headDim, qw.eff, eps, c.offset).out;
          expQ.set(applyRoPE(n, t), (t * c.numHeads + h) * c.headDim);
        }
        for (let h = 0; h < c.numKVHeads; h++) {
          const n = rmsNormRowF64(qkv, t * qkvSize + qSize + h * c.headDim, c.headDim, kw.eff, eps, c.offset).out;
          expK.set(applyRoPE(n, t), (t * c.numKVHeads + h) * c.headDim);
        }
        expV.set(qkv.subarray(t * qkvSize + qSize + kSize, (t + 1) * qkvSize), t * vSize);
      }

      const qkvBuf = makeBuf(qkv, owned);
      const cosBuf = makeBuf(freqsCos, owned);
      const sinBuf = makeBuf(freqsSin, owned);
      const qOut = makePoisonedF32(qRows * c.headDim, owned);
      const kOut = makePoisonedF32(kRows * c.headDim, owned);
      const vOut = makePoisonedF32(totalV, owned);
      await unifiedKernelWrapper('split_qkv_rmsnorm_rope_qk', device, 'default',
        [qkvBuf, qw.buf, kw.buf, cosBuf, sinBuf, qOut, kOut, vOut],
        { num_tokens: c.numTokens, q_size: qSize, k_size: kSize, v_size: vSize, num_heads: c.numHeads, num_kv_heads: c.numKVHeads, head_dim: c.headDim, workgroup_stride: c.stride, qk_rows: qkRows, total_v: totalV, start_pos: c.startPos, rotary_dim: c.rotaryDim, eps, interleaved: c.interleaved, _pad1: 0, _pad2: 0 },
        [c.stride, wgY, 1],
        { WORKGROUP_SIZE: c.wg, RMS_NORM_OFFSET: c.offset, Q_WEIGHT_IS_F16: c.qF16, K_WEIGHT_IS_F16: c.kF16 });
      const gotQ = await readF32(qOut, qRows * c.headDim + CANARY_COUNT);
      const gotK = await readF32(kOut, kRows * c.headDim + CANARY_COUNT);
      const gotV = await readF32(vOut, totalV + CANARY_COUNT);
      assertF32Canary(gotQ, qRows * c.headDim, `rope(${c.headDim},${c.interleaved}).q`);
      assertF32Canary(gotK, kRows * c.headDim, `rope(${c.headDim},${c.interleaved}).k`);
      assertF32Canary(gotV, totalV, `rope(${c.headDim},${c.interleaved}).v`);
      for (let i = 0; i < totalV; i++) assert.equal(gotV[i], expV[i], `rope(${c.headDim}).v[${i}]`);
      const eq = assertClose(gotQ, expQ, qRows * c.headDim, 3e-5, 2e-5, `rope(${c.headDim},${c.interleaved}).q`);
      const ek = assertClose(gotK, expK, kRows * c.headDim, 3e-5, 2e-5, `rope(${c.headDim},${c.interleaved}).k`);
      summary.split_qkv_rmsnorm_rope_qk.f32MaxAbs = Math.max(summary.split_qkv_rmsnorm_rope_qk.f32MaxAbs, eq, ek);

      if (caps.hasF16) {
        const qOut2 = makePoisonedF32(qRows * c.headDim, owned);
        const kCache = makePoisonedF16(kRows * c.headDim, owned, c.kvDstOffset, CANARY_COUNT);
        const vCache = makePoisonedF16(totalV, owned, c.kvDstOffset, CANARY_COUNT);
        await unifiedKernelWrapper('split_qkv_rmsnorm_rope_qk_f16kv_cache', device, 'default',
          [qkvBuf, qw.buf, kw.buf, cosBuf, sinBuf, qOut2, kCache, vCache],
          { num_tokens: c.numTokens, q_size: qSize, k_size: kSize, v_size: vSize, num_heads: c.numHeads, num_kv_heads: c.numKVHeads, head_dim: c.headDim, workgroup_stride: c.stride, qk_rows: qkRows, total_v: totalV, start_pos: c.startPos, rotary_dim: c.rotaryDim, eps, kv_dst_offset: c.kvDstOffset, interleaved: c.interleaved, _pad2: 0 },
          [c.stride, wgY, 1],
          { WORKGROUP_SIZE: c.wg, RMS_NORM_OFFSET: c.offset, Q_WEIGHT_IS_F16: c.qF16, K_WEIGHT_IS_F16: c.kF16 });
        const gotQ2 = await readF32(qOut2, qRows * c.headDim + CANARY_COUNT);
        const gotK16 = await readU16(kCache, c.kvDstOffset + kRows * c.headDim + CANARY_COUNT);
        const gotV16 = await readU16(vCache, c.kvDstOffset + totalV + CANARY_COUNT);
        assertF32Canary(gotQ2, qRows * c.headDim, `rope_f16kv(${c.headDim}).q`);
        assertU16Canary(gotK16, c.kvDstOffset, kRows * c.headDim, CANARY_COUNT, `rope_f16kv(${c.headDim}).k`);
        assertU16Canary(gotV16, c.kvDstOffset, totalV, CANARY_COUNT, `rope_f16kv(${c.headDim}).v`);
        for (let i = 0; i < totalV; i++) {
          assert.equal(gotV16[c.kvDstOffset + i], gpuFloat32ToFloat16(expV[i]), `rope_f16kv(${c.headDim}).v[${i}]`);
        }
        assertClose(gotQ2, expQ, qRows * c.headDim, 3e-5, 2e-5, `rope_f16kv(${c.headDim}).q`);
        const ek16 = assertF16Close(gotK16, expK, kRows * c.headDim, 5e-3, 5e-3, `rope_f16kv(${c.headDim}).k`, c.kvDstOffset, gpuFloat32ToFloat16);
        summary.split_qkv_rmsnorm_rope_qk.f16KvMaxAbs = Math.max(summary.split_qkv_rmsnorm_rope_qk.f16KvMaxAbs, ek16);
      }
    } finally {
      owned.forEach((buf) => buf.destroy());
    }
  }

  assert.deepEqual(gpuErrors, [], `WebGPU validation errors: ${gpuErrors.join('; ')}`);
  console.log(JSON.stringify({ test: 'forward-norm-striped-parity-gpu', passed: true, f16RoundingMode, summary }));
} finally {
  destroyDevice();
  releaseNodeWebGPU();
}
