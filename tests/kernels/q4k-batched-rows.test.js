// Every batched Q4_K kernel, at row counts that fill, underfill and span its four-row workgroup.
// Weights are random. Each input row is zero except for two ones, so every expected output is the sum of
// two weights, exact even in F16: a neighbouring row, a wrong nibble or a dropped block cannot pass.
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, destroyDevice } from '../../src/gpu/device.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';
import { readbackBuffer } from '../../src/gpu/readback-buffer.js';
import { f32ToF16Array } from '../../src/inference/kv-cache/types.js';
import { getMatmulConfig } from '../../src/gpu/kernels/matmul-selection.js';
import { calculateMatmulDispatch, createMatmulUniformBuffer } from '../../src/gpu/kernels/matmul-dispatch.js';

const gpu = await probeNodeGPU();
if (!gpu.ready) {
  assert(!process.argv.includes('--require-gpu'), gpu.reason);
  console.log('q4k-batched-rows: skipped: ' + gpu.reason); process.exit(0);
}
const device = getDevice();
const { STORAGE, COPY_DST, COPY_SRC } = GPUBufferUsage;
const VARIANTS = [
  { variant: 'q4_fused_batched', inputF16: false, outputF16: false },
  { variant: 'q4_fused_batched_f16', inputF16: false, outputF16: true },
  { variant: 'q4_fused_batched_f16a', inputF16: true, outputF16: true },
  { variant: 'q4_fused_batched_f16acc_f16a', inputF16: true, outputF16: true },
].filter(({ outputF16 }) => !outputF16 || device.features.has('shader-f16'));
const BLOCK_BYTES = 144, N = 17;
// One block; a last block that is only partly used; more blocks than the kernels have lanes.
const WIDTHS = [256, 600, 65 * 256];
const ROWS = [1, 2, 4, 5, 7, 67];

let state = 7;
const randomBelow = (limit) => {
  state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
  return Math.floor((state / 2 ** 32) * limit);
};
function createWeights(blocksPerRow) {
  const bytes = new Uint8Array(N * blocksPerRow * BLOCK_BYTES), view = new DataView(bytes.buffer);
  for (let i = 0; i < bytes.length; i += 1) bytes[i] = randomBelow(256);
  const step = f32ToF16Array(new Float32Array([1 / 32]))[0];
  for (let offset = 0; offset < bytes.length; offset += BLOCK_BYTES) {
    view.setUint16(offset, step, true); view.setUint16(offset + 2, step, true);
  }
  return bytes;
}
// llama.cpp Q4_K layout: eight 6-bit scales and minimums in 12 bytes, then nibbles in 64-weight groups.
function weightAt(bytes, blocksPerRow, column, k) {
  const start = (column * blocksPerRow + Math.floor(k / 256)) * BLOCK_BYTES, element = k % 256, j = element >> 5;
  const packed = (i) => bytes[start + 4 + i];
  const scale = j < 4 ? packed(j) & 63 : (packed(j + 4) & 15) | ((packed(j - 4) >> 6) << 4);
  const minimum = j < 4 ? packed(j + 4) & 63 : (packed(j + 4) >> 4) | ((packed(j) >> 6) << 4);
  const pair = bytes[start + 16 + (element >> 6) * 32 + (element & 31)];
  return (scale * (element & 32 ? pair >> 4 : pair & 15) - minimum) / 32;
}

let checked = 0;
try {
  for (const { variant, inputF16, outputF16 } of VARIANTS) {
    const config = getMatmulConfig(variant, null);
    const code = await fs.readFile(new URL(`../../src/gpu/kernels/${config.shaderFile}`, import.meta.url), 'utf8');
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto',
      compute: { module: device.createShaderModule({ code }), entryPoint: config.entryPoint } });
    for (const K of WIDTHS) for (const M of ROWS) {
      const owned = [];
      const buffer = (size, usage, data) => {
        const created = device.createBuffer({ size, usage }); owned.push(created);
        if (data) device.queue.writeBuffer(created, 0, data);
        return created;
      };
      try {
        const blocksPerRow = Math.ceil(K / 256), weights = createWeights(blocksPerRow);
        const ones = Array.from({ length: M }, (_, m) => [K - 1 - ((m * 37) % K), (m * 101 + 5) % K]);
        const input = new Float32Array(M * K);
        ones.forEach((positions, m) => positions.forEach((k) => { input[m * K + k] += 1; }));
        const inputData = inputF16 ? f32ToF16Array(input) : input;
        const outputBytes = Math.ceil((M * N * (outputF16 ? 2 : 4)) / 4) * 4;
        const inputBuffer = buffer(inputData.byteLength, STORAGE | COPY_DST, inputData);
        const weightBuffer = buffer(weights.byteLength, STORAGE | COPY_DST, weights);
        const output = buffer(outputBytes, STORAGE | COPY_SRC);
        const plan = calculateMatmulDispatch(variant, true, false, false, M, N, config);
        const uniform = createMatmulUniformBuffer('batched-rows', config, M, N, K, 1, true, true, plan.uniformWorkgroupsX, null, device);
        owned.push(uniform);
        const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uniform } }, { binding: 1, resource: { buffer: inputBuffer } },
          { binding: 2, resource: { buffer: weightBuffer } }, { binding: outputF16 ? 4 : 3, resource: { buffer: output } },
        ] });
        const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
        pass.setPipeline(pipeline); pass.setBindGroup(0, bindGroup); pass.dispatchWorkgroups(...plan.workgroups); pass.end();
        device.queue.submit([encoder.finish()]);
        const raw = await readbackBuffer(device, output, outputBytes);
        const actual = outputF16 ? new Uint16Array(raw) : new Float32Array(raw);
        const sums = Float32Array.from({ length: M * N }, (_, i) => ones[Math.floor(i / N)]
          .reduce((sum, k) => sum + weightAt(weights, blocksPerRow, i % N, k), 0));
        const expected = outputF16 ? f32ToF16Array(sums) : sums;
        for (let i = 0; i < M * N; i += 1) {
          assert.equal(actual[i], expected[i], `${variant}, ${M} rows of ${K}: row ${Math.floor(i / N)}, column ${i % N}`);
          checked += 1;
        }
      } finally { for (const created of owned) created.destroy(); }
    }
  }
  console.log(`q4k-batched-rows: ${checked} outputs exact across ${VARIANTS.length} of 4 kernels`
    + (VARIANTS.length < 4 ? '; the device has no shader-f16, so the F16 kernels did not run' : ''));
} finally { destroyDevice(); await releaseNodeWebGPU(); }
