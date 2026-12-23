// Head-width Q/K normalisation against a CPU reference, for power-of-two head widths (one
// thread per component) and for others (the shader's default workgroup).
import assert from 'node:assert/strict';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, destroyDevice } from '../../src/gpu/device.js';
import { createTensor } from '../../src/gpu/tensor.js';
import { runRMSNormQK } from '../../src/gpu/kernels/rmsnorm-qk.js';

const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!process.argv.includes('--require-gpu'), probe.reason);
  console.log(`rmsnorm-qk-reference: skipped (${probe.reason})`);
} else {
  const device = getDevice(), errors = [], rows = [];
  device.addEventListener('uncapturederror', (event) => errors.push(event.error.message));
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, eps = 1e-6;
  const upload = (data) => {
    const buffer = device.createBuffer({ size: data.byteLength, usage });
    device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  };
  const read = async (buffer, bytes) => {
    const staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, bytes);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(staging.getMappedRange().slice(0));
    staging.destroy();
    return values;
  };
  try {
    for (const [headDim, numTokens] of [[128, 37], [64, 5], [256, 9], [96, 7]]) {
      const numHeads = 6, numKVHeads = 2, options = { numTokens, numHeads, numKVHeads, headDim };
      const make = (count, step) => Float32Array.from({ length: count * headDim }, (_, i) => Math.sin(i * step) * (1 + i % 7));
      const inputs = [make(numTokens * numHeads, 0.17), make(numTokens * numKVHeads, 0.23)];
      const weights = [make(1, 0.31), make(1, 0.41)].map((row) => row.map((value) => 1 + value * 0.05));
      const [q, k] = inputs.map((data, i) => createTensor(upload(data), 'f32', [data.length / headDim, headDim], `qk_${i}`));
      const result = await runRMSNormQK(q, k, upload(weights[0]), upload(weights[1]), eps, options);
      let maxRelativeError = 0;
      for (const [i, tensor] of [result.q, result.k].entries()) {
        const actual = await read(tensor.buffer, inputs[i].byteLength);
        for (let row = 0; row < inputs[i].length / headDim; row++) {
          const source = inputs[i].subarray(row * headDim, (row + 1) * headDim);
          const scale = 1 / Math.sqrt(source.reduce((sum, value) => sum + value * value, 0) / headDim + eps);
          source.forEach((value, d) => {
            const expected = value * scale * weights[i][d];
            const error = Math.abs(actual[row * headDim + d] - expected);
            assert(error <= 1e-6 + 2e-6 * Math.abs(expected), `headDim=${headDim} row=${row} d=${d}: ${actual[row * headDim + d]} vs ${expected}`);
            maxRelativeError = Math.max(maxRelativeError, error / Math.max(1e-3, Math.abs(expected)));
          });
        }
      }
      rows.push({ headDim, numTokens, maxRelativeError });
    }
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({ passed: true, rows }));
  } finally {
    destroyDevice();
  }
}
