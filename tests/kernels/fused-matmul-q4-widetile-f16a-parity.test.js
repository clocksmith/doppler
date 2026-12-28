import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { destroyDevice, getDevice } from '../../src/gpu/device.js';
import { quantizeQ4_KRef } from './reference/dequant.js';
import { dequantQ4KRowsRef } from './reference/fused-ffn-q4k.js';
import { f32ToF16Array, f16ToF32Bits } from '../../src/inference/kv-cache/types.js';
import { getMatmulConfig } from '../../src/gpu/kernels/matmul-selection.js';
import { calculateMatmulDispatch } from '../../src/gpu/kernels/matmul-dispatch.js';

const rootDir = join(dirname(fileURLToPath(import.meta.url)), '..');
const kernelSrc = readFileSync(join(rootDir, '../src/gpu/kernels/fused_matmul_q4_widetile_f16a.wgsl'), 'utf8');

const partialTile = process.argv.includes('--partial-tile');
const M = partialTile ? 19 : 4;
const K = partialTile ? 512 : 1536;
const N = partialTile ? 517 : 6144;
const TILE_M = partialTile ? 8 : 4;
const TILE_N = partialTile ? 128 : 256;
const constants = { TILE_M, TILE_N };
const outputBytes = Math.ceil(M * N * 2 / 4) * 4;
const numBlocksPerRow = Math.ceil(K / 256);
const blockBytes = 144;
// The kernel adds up in 16 bits. WGSL lets a GPU add the terms of a dot product in any order and fuse them, so
// correct GPUs differ: the largest error seen was 7.8e-3 on an Apple GPU and 1.4e-2 on an AMD GPU.
const MAX_ABS_ERROR = 0.03;
const MAX_RMS_ERROR = 4e-3;

const gpu = await probeNodeGPU();
if (!gpu.ready) {
  assert(!partialTile, 'Physical partial-tile qualification requires a GPU: ' + gpu.reason);
  console.log(`fused-matmul-q4-widetile-f16a-parity.test: skipped (${gpu.reason})`);
  process.exit(0);
}

const device = getDevice();

function makePrng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

const rng = makePrng(7);

const inputF32 = new Float32Array(M * K);
for (let i = 0; i < inputF32.length; i++) inputF32[i] = (rng() - 0.5) * 1.0;
const inputF16 = f32ToF16Array(inputF32);

const wF32 = new Float32Array(N * K);
for (let i = 0; i < wF32.length; i++) wF32[i] = (rng() - 0.5) * 0.1;

function capsuleRows(weights, numRows, kPerRow) {
  const numBlocks = Math.ceil(kPerRow / 256);
  const packed = new Uint8Array(numRows * numBlocks * blockBytes);
  for (let row = 0; row < numRows; row++) {
    const rowSlice = weights.subarray(row * kPerRow, (row + 1) * kPerRow);
    const rowPacked = quantizeQ4_KRef(rowSlice, numBlocks);
    packed.set(rowPacked, row * numBlocks * blockBytes);
  }
  return packed;
}

const Wq = capsuleRows(wF32, N, K);

const wDeq = dequantQ4KRowsRef(Wq, N, K);
const expectedF32 = new Float32Array(M * N);
const inputF32FromF16 = new Float32Array(M * K);
for (let i = 0; i < inputF32FromF16.length; i++) inputF32FromF16[i] = f16ToF32Bits(inputF16[i]);
const alpha = 1.0;
for (let m = 0; m < M; m++) {
  for (let n = 0; n < N; n++) {
    let s = 0;
    const rowBase = n * K;
    const inBase = m * K;
    for (let k = 0; k < K; k++) {
      s += inputF32FromF16[inBase + k] * wDeq[rowBase + k];
    }
    expectedF32[m * N + n] = s * alpha;
  }
}

const module_ = device.createShaderModule({ code: kernelSrc, label: 'widetile_f16a_parity' });
const pipeline = await device.createComputePipelineAsync({
  label: 'widetile_f16a_parity_pipeline',
  layout: 'auto',
  compute: { module: module_, entryPoint: 'main', constants },
});

function makeStorageBuffer(data, label, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) {
  const size = Math.ceil(data.byteLength / 4) * 4;
  const buf = device.createBuffer({ label, size, usage });
  device.queue.writeBuffer(buf, 0, data);
  return buf;
}

const inputBuf = makeStorageBuffer(inputF16, 'parity_input_f16');
const wBuf = makeStorageBuffer(Wq, 'parity_w_q4k');

const outputBuf = device.createBuffer({
  label: 'parity_output_f16',
  size: outputBytes,
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
});
// A missing partial row/column must fail even when its expected value is small.
device.queue.writeBuffer(outputBuf, 0, new Uint16Array(outputBytes / 2).fill(0x7e00));

const uniformBytes = new ArrayBuffer(32);
const dv = new DataView(uniformBytes);
dv.setUint32(0, M, true);
dv.setUint32(4, N, true);
dv.setUint32(8, K, true);
dv.setFloat32(12, alpha, true);
dv.setUint32(16, numBlocksPerRow, true);

const uniformBuf = device.createBuffer({
  label: 'parity_uniforms',
  size: 32,
  usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
});
device.queue.writeBuffer(uniformBuf, 0, new Uint8Array(uniformBytes));

const bindGroup = device.createBindGroup({
  label: 'parity_bind_group',
  layout: pipeline.getBindGroupLayout(0),
  entries: [
    { binding: 0, resource: { buffer: uniformBuf } },
    { binding: 1, resource: { buffer: inputBuf } },
    { binding: 2, resource: { buffer: wBuf } },
    { binding: 4, resource: { buffer: outputBuf } },
  ],
});

const config = getMatmulConfig('q4_fused_widetile_f16a', constants);
const { workgroups } = calculateMatmulDispatch('q4_fused_widetile_f16a', true, false, false, M, N, config);
assert.deepEqual(workgroups, [Math.ceil(N / TILE_N), Math.ceil(M / TILE_M), 1]);

const encoder = device.createCommandEncoder({ label: 'parity_encoder' });
const pass = encoder.beginComputePass({ label: 'parity_pass' });
pass.setPipeline(pipeline);
pass.setBindGroup(0, bindGroup);
pass.dispatchWorkgroups(...workgroups);
pass.end();

const stagingBuf = device.createBuffer({
  label: 'parity_staging',
  size: outputBytes,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});
encoder.copyBufferToBuffer(outputBuf, 0, stagingBuf, 0, outputBytes);
device.queue.submit([encoder.finish()]);

await stagingBuf.mapAsync(GPUMapMode.READ);
const actualU16 = new Uint16Array(stagingBuf.getMappedRange().slice(0));
stagingBuf.unmap();

const actualF32 = new Float32Array(M * N);
for (let i = 0; i < actualF32.length; i++) actualF32[i] = f16ToF32Bits(actualU16[i]);

let maxAbsDiff = 0;
let maxRelDiff = 0;
let squares = 0;
let nanCount = 0;
let infCount = 0;
let firstDiff = -1;
let firstNan = -1;
for (let i = 0; i < expectedF32.length; i++) {
  if (Number.isNaN(actualF32[i])) {
    nanCount++;
    if (firstNan < 0) firstNan = i;
    continue;
  }
  if (!Number.isFinite(actualF32[i])) {
    infCount++;
    if (firstDiff < 0) firstDiff = i;
    continue;
  }
  const d = Math.abs(actualF32[i] - expectedF32[i]);
  if (d > maxAbsDiff) maxAbsDiff = d;
  squares += d * d;
  const denom = Math.max(Math.abs(expectedF32[i]), 1e-3);
  const rd = d / denom;
  if (rd > maxRelDiff) maxRelDiff = rd;
  if (d > MAX_ABS_ERROR && firstDiff < 0) firstDiff = i;
}
const rmsDiff = Math.sqrt(squares / expectedF32.length);

console.log(`fused-matmul-q4-widetile-f16a-parity:`);
console.log(`  shape M=${M} K=${K} N=${N} TILE_M=${TILE_M} TILE_N=${TILE_N}`);
console.log(`  max_abs_diff=${maxAbsDiff.toExponential(3)} limit=${MAX_ABS_ERROR} rms_diff=${rmsDiff.toExponential(3)} limit=${MAX_RMS_ERROR} max_rel_diff=${maxRelDiff.toExponential(3)}`);
console.log(`  nan_count=${nanCount} inf_count=${infCount} first_nan_idx=${firstNan} first_diff_idx=${firstDiff}`);
console.log(`  actual[0..6]=${Array.from(actualF32.subarray(0, 6)).map(x => x.toFixed(4))}`);
console.log(`  expected[0..6]=${Array.from(expectedF32.subarray(0, 6)).map(x => x.toFixed(4))}`);

inputBuf.destroy();
wBuf.destroy();
outputBuf.destroy();
uniformBuf.destroy();
stagingBuf.destroy();
destroyDevice();

assert.equal(nanCount, 0, `widetile_f16a produced ${nanCount} NaN outputs at first idx=${firstNan}`);
assert.equal(infCount, 0, `widetile_f16a produced ${infCount} Inf outputs at first idx=${firstDiff}`);
assert.ok(maxAbsDiff <= MAX_ABS_ERROR, `widetile_f16a max_abs_diff=${maxAbsDiff}, limit ${MAX_ABS_ERROR}, first at ${firstDiff}`);
assert.ok(rmsDiff <= MAX_RMS_ERROR, `widetile_f16a rms_diff=${rmsDiff}, limit ${MAX_RMS_ERROR}`);

console.log('fused-matmul-q4-widetile-f16a-parity.test: ok');
