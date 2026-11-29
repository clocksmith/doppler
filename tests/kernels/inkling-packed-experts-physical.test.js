import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { bootstrapNodeWebGPU } from '../../src/tooling/node-webgpu.js';
import { initDevice, getDevice } from '../../src/gpu/device.js';
import { createWeightBuffer } from '../../src/gpu/weight-buffer.js';
import { runInklingExpertDequant, runInklingMoE } from '../../src/gpu/kernels/inkling-ops.js';

const boot = await bootstrapNodeWebGPU();
assert.equal(boot.ok, true, `Physical WebGPU required: ${boot.detail ?? 'unavailable'}`);
await initDevice();
const device = getDevice();
assert.ok(device);

const fixture = JSON.parse(
  readFileSync(new URL('../fixtures/inkling2-mini/packed-experts-golden.json', import.meta.url), 'utf8')
);
const { dims, shared, nvfp4, mxfp8 } = fixture;

const allocated = [];

function decodeBytes(b64) {
  return new Uint8Array(Buffer.from(b64, 'base64'));
}

function decodeF32(b64) {
  const bytes = Buffer.from(b64, 'base64');
  return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

function uploadBytes(bytes) {
  const paddedLen = Math.max(4, Math.ceil(bytes.byteLength / 4) * 4);
  const padded = new Uint8Array(paddedLen);
  padded.set(bytes);
  const buf = device.createBuffer({
    size: paddedLen,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  device.queue.writeBuffer(buf, 0, padded);
  allocated.push(buf);
  return buf;
}

function uploadF32(arr) {
  const buf = device.createBuffer({
    size: Math.max(4, arr.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  device.queue.writeBuffer(buf, 0, arr);
  allocated.push(buf);
  return buf;
}

async function readF32(buf, count) {
  const byteLength = count * 4;
  const staging = device.createBuffer({
    size: byteLength,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, staging, 0, byteLength);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  return out;
}

function assertAllClose(actual, expected, atol, rtol, label) {
  assert.equal(actual.length, expected.length, `${label}: length mismatch`);
  let maxAbs = 0;
  let maxRel = 0;
  for (let i = 0; i < actual.length; i += 1) {
    assert.ok(Number.isFinite(actual[i]), `${label}: non-finite at ${i}: ${actual[i]}`);
    const abs = Math.abs(actual[i] - expected[i]);
    if (abs > maxAbs) maxAbs = abs;
    const tol = atol + rtol * Math.abs(expected[i]);
    assert.ok(
      abs <= tol,
      `${label}[${i}]: got ${actual[i]}, expected ${expected[i]} (abs=${abs}, tol=${tol})`
    );
    const rel = abs / Math.max(1e-3, Math.abs(expected[i]));
    if (rel > maxRel) maxRel = rel;
  }
  return { maxAbs, maxRel };
}

// === 1. Independent Golden Dequant Slice Validation: NVFP4 (layers 0-19) ===
const nvW13 = {
  format: 'nvfp4',
  weights: uploadBytes(decodeBytes(nvfp4.w13WeightsU8)),
  scales: uploadBytes(decodeBytes(nvfp4.w13ScalesE4M3)),
  amax: uploadF32(decodeF32(nvfp4.w13AmaxF32)),
  outerScaleDenom: uploadF32(decodeF32(nvfp4.w13DenomF32)),
  rowInterleaved: true,
};
const nvW2 = {
  format: 'nvfp4',
  weights: uploadBytes(decodeBytes(nvfp4.w2WeightsU8)),
  scales: uploadBytes(decodeBytes(nvfp4.w2ScalesE4M3)),
  amax: uploadF32(decodeF32(nvfp4.w2AmaxF32)),
  outerScaleDenom: uploadF32(decodeF32(nvfp4.w2DenomF32)),
  rowInterleaved: false,
};

const nvW13RawTensor = await runInklingExpertDequant(null, nvW13, {
  expertIdx: 0,
  outDim: 2 * dims.intermediateSize,
  inDim: dims.hiddenSize,
  rowInterleaved: false,
});
const nvW13RawOut = await readF32(nvW13RawTensor.buffer, 2 * dims.intermediateSize * dims.hiddenSize);
const nvW13RawDiff = assertAllClose(nvW13RawOut, decodeF32(nvfp4.goldenDequantW13RawExpert0F32), 1e-7, 1e-6, 'NVFP4 raw dequant');
nvW13RawTensor.buffer.destroy();

const nvW13DeintTensor = await runInklingExpertDequant(null, nvW13, {
  expertIdx: 0,
  outDim: 2 * dims.intermediateSize,
  inDim: dims.hiddenSize,
  rowInterleaved: true,
});
const nvW13DeintOut = await readF32(nvW13DeintTensor.buffer, 2 * dims.intermediateSize * dims.hiddenSize);
const nvW13DeintDiff = assertAllClose(nvW13DeintOut, decodeF32(nvfp4.goldenDequantW13DeinterleavedExpert0F32), 1e-7, 1e-6, 'NVFP4 deinterleaved dequant');
nvW13DeintTensor.buffer.destroy();

const nvW2Tensor = await runInklingExpertDequant(null, nvW2, {
  expertIdx: 2,
  outDim: dims.hiddenSize,
  inDim: dims.intermediateSize,
  rowInterleaved: false,
});
const nvW2Out = await readF32(nvW2Tensor.buffer, dims.hiddenSize * dims.intermediateSize);
const nvW2Diff = assertAllClose(nvW2Out, decodeF32(nvfp4.goldenDequantW2Expert2F32), 1e-7, 1e-6, 'NVFP4 w2 dequant');
nvW2Tensor.buffer.destroy();

// === 2. Independent Golden Dequant Slice Validation: MXFP8 (layers 20-23) ===
const mxW13 = {
  format: 'mxfp8',
  weights: uploadBytes(decodeBytes(mxfp8.w13WeightsE4M3)),
  scales: uploadBytes(decodeBytes(mxfp8.w13ScalesUE8M0)),
  rowInterleaved: true,
};
const mxW2 = {
  format: 'mxfp8',
  weights: uploadBytes(decodeBytes(mxfp8.w2WeightsE4M3)),
  scales: uploadBytes(decodeBytes(mxfp8.w2ScalesUE8M0)),
  rowInterleaved: false,
};

const mxW13RawTensor = await runInklingExpertDequant(null, mxW13, {
  expertIdx: 0,
  outDim: 2 * dims.intermediateSize,
  inDim: dims.hiddenSize,
  rowInterleaved: false,
});
const mxW13RawOut = await readF32(mxW13RawTensor.buffer, 2 * dims.intermediateSize * dims.hiddenSize);
const mxW13RawDiff = assertAllClose(mxW13RawOut, decodeF32(mxfp8.goldenDequantW13RawExpert0F32), 1e-7, 1e-6, 'MXFP8 raw dequant');
mxW13RawTensor.buffer.destroy();

const mxW13DeintTensor = await runInklingExpertDequant(null, mxW13, {
  expertIdx: 0,
  outDim: 2 * dims.intermediateSize,
  inDim: dims.hiddenSize,
  rowInterleaved: true,
});
const mxW13DeintOut = await readF32(mxW13DeintTensor.buffer, 2 * dims.intermediateSize * dims.hiddenSize);
const mxW13DeintDiff = assertAllClose(mxW13DeintOut, decodeF32(mxfp8.goldenDequantW13DeinterleavedExpert0F32), 1e-7, 1e-6, 'MXFP8 deinterleaved dequant');
mxW13DeintTensor.buffer.destroy();

const mxW2Tensor = await runInklingExpertDequant(null, mxW2, {
  expertIdx: 3,
  outDim: dims.hiddenSize,
  inDim: dims.intermediateSize,
  rowInterleaved: false,
});
const mxW2Out = await readF32(mxW2Tensor.buffer, dims.hiddenSize * dims.intermediateSize);
const mxW2Diff = assertAllClose(mxW2Out, decodeF32(mxfp8.goldenDequantW2Expert3F32), 1e-7, 1e-6, 'MXFP8 w2 dequant');
mxW2Tensor.buffer.destroy();

// === 3. End-to-End Fused Packed MoE (NVFP4 & MXFP8) vs Transformers Inkling2LoopSparseMoeBlock ===
const hiddenInBuf = uploadF32(decodeF32(shared.hiddenInF32));
const routerWeightBuf = createWeightBuffer(
  uploadF32(decodeF32(shared.routerWeightF32)),
  'f32',
  'row',
  [dims.numExperts, dims.hiddenSize],
  'router_weight'
);
const correctionBiasBuf = uploadF32(decodeF32(shared.correctionBiasF32));

const nvMoeTensor = await runInklingMoE(
  null,
  hiddenInBuf,
  {
    routerWeight: routerWeightBuf,
    correctionBias: correctionBiasBuf,
    gateUpProj: nvW13,
    downProj: nvW2,
  },
  dims
);
const nvMoeOut = await readF32(nvMoeTensor.buffer, dims.numTokens * dims.hiddenSize);
const nvMoeDiff = assertAllClose(nvMoeOut, decodeF32(nvfp4.goldenMoeOutF32), 1e-5, 1e-4, 'NVFP4 MoE');
nvMoeTensor.buffer.destroy();

const mxMoeTensor = await runInklingMoE(
  null,
  hiddenInBuf,
  {
    routerWeight: routerWeightBuf,
    correctionBias: correctionBiasBuf,
    gateUpProj: mxW13,
    downProj: mxW2,
  },
  dims
);
const mxMoeOut = await readF32(mxMoeTensor.buffer, dims.numTokens * dims.hiddenSize);
const mxMoeDiff = assertAllClose(mxMoeOut, decodeF32(mxfp8.goldenMoeOutF32), 1e-4, 1e-4, 'MXFP8 MoE');
mxMoeTensor.buffer.destroy();

for (const buf of allocated) buf.destroy();

console.log(
  `inkling-packed-experts-physical.test: ALL PASSED! ` +
  `nvfp4Deq=${nvW13DeintDiff.maxAbs.toExponential(2)}, ` +
  `mxfp8Deq=${mxW13DeintDiff.maxAbs.toExponential(2)}, ` +
  `nvfp4MoE=${nvMoeDiff.maxAbs.toExponential(2)} (rel=${nvMoeDiff.maxRel.toExponential(2)}), ` +
  `mxfp8MoE=${mxMoeDiff.maxAbs.toExponential(2)} (rel=${mxMoeDiff.maxRel.toExponential(2)})`
);
process.exit(0);
