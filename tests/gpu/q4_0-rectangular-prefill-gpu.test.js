import assert from 'node:assert/strict';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { packedFixture, decodePacked, projectReference } from '../helpers/q4_0-fixture.js';
import { getDevice, destroyDevice } from '../../src/gpu/device.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';
import { acquireBuffer, releaseBuffer, uploadData, readBuffer } from '../../src/memory/buffer-pool.js';
import { createTensor } from '../../src/gpu/tensor.js';
import { createWeightBuffer } from '../../src/gpu/weight-buffer.js';
import { createCommandRecorder } from '../../src/gpu/command-recorder.js';
import { getKernelConfig } from '../../src/gpu/kernels/kernel-configs.js';
import { runQ40Matmul, recordQ40Matmul } from '../../src/gpu/kernels/q4_0.js';

const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  console.log(`q4_0-rectangular-prefill-gpu.test: skipped (${probe.reason})`);
  process.exit(0);
}
const device = getDevice(), owned = [], errors = [], cases = [], skipped = new Set();
device.addEventListener('uncapturederror', event => errors.push(event.error.message));
const upload = values => {
  const buffer = acquireBuffer(Math.ceil(values.byteLength / 4) * 4);
  owned.push(buffer); uploadData(buffer, values); return buffer;
};

const FORMATS = {
  q4_0: { blockValues: 32, blockBytes: 18, shapes: [[3, 7, 64], [28, 35, 288], [53, 64, 288], [65, 67, 512], [129, 131, 512], [4, 31, 5120]],
    variants: ['q4_0_prefill_tile64', 'q4_0_prefill_tile64_bounded', 'q4_0_prefill_tile64x128_bounded',
      'q4_0_prefill_tile64x128', 'q4_0_prefill_tile128', 'q4_0_prefill_tile128_bounded'] },
  q4_1: { blockValues: 32, blockBytes: 20, shapes: [[3, 7, 64], [28, 35, 288], [53, 64, 288], [65, 67, 512], [129, 131, 512], [4, 31, 5120]],
    variants: ['q4_1_prefill_tile64', 'q4_1_prefill_tile64_bounded', 'q4_1_prefill_tile64x128_bounded',
      'q4_1_prefill_tile128', 'q4_1_prefill_tile128_bounded'] },
  q5_0: { blockValues: 32, blockBytes: 22, shapes: [[3, 7, 64], [28, 35, 288], [53, 64, 288], [65, 67, 512], [129, 131, 512], [4, 31, 5120]],
    variants: ['q5_0_prefill_tile64', 'q5_0_prefill_tile64x128_bounded'] },
  q8_0: { blockValues: 32, blockBytes: 34, shapes: [[3, 7, 64], [28, 35, 288], [53, 64, 288], [65, 67, 512], [129, 131, 512], [4, 31, 5120]],
    variants: ['q8_0_prefill_tile64', 'q8_0_prefill_tile64x128_bounded'] },
  q6k: { blockValues: 256, blockBytes: 210, shapes: [[3, 7, 256], [28, 35, 256], [53, 64, 256], [65, 67, 512], [129, 131, 512], [4, 31, 5120]],
    variants: ['q6k_prefill_tile64', 'q6k_prefill_tile64x128_bounded'] },
};

try {
  for (const [dtype, spec] of Object.entries(FORMATS)) {
    const { variants, shapes, blockValues, blockBytes } = spec;
    for (const [M, N, K] of shapes) {
      const packed = packedFixture(dtype, 2 * N, K);
      const values = Float32Array.from({ length: M * K + 4 }, (_, i) => Math.sin(i * 0.13) * 0.01);
      const input = createTensor(upload(values), 'f32', [values.length]);
      const weights = createWeightBuffer(upload(packed), dtype, 'row', [2, N, K]);
      const expected = projectReference(values.subarray(1), decodePacked(dtype, packed, 2 * N, K).subarray(K), M, N, K);
      let baseline = null;
      for (const variant of variants) {
        if (getKernelConfig('matmul', variant).sharedMemory > device.limits.maxComputeWorkgroupStorageSize) {
          skipped.add(variant); continue;
        }
        for (const recorded of [false, true]) {
          const output = upload(new Float32Array(M * N + 8).fill(-12345));
          const recorder = recorded ? createCommandRecorder('rectangular_reference') : null;
          const options = { variant, outputDtype: 'f32', outputBuffer: output, alpha: 0.5,
            aOffset: 4, bOffset: K / blockValues * blockBytes, cOffset: 16 };
          try {
            if (recorder) {
              await recordQ40Matmul(recorder, input, weights, M, N, K, options);
              await recorder.submitAndWait();
            } else await runQ40Matmul(input, weights, M, N, K, options);
          } finally { await recorder?.abort(); }
          const actual = new Float32Array(await readBuffer(output, (M * N + 8) * 4));
          let maxAbs = 0;
          for (let i = 0; i < M * N; i++) {
            const delta = Math.abs(actual[4 + i] - expected[i] * 0.5);
            maxAbs = Math.max(maxAbs, delta);
            assert.ok(Number.isFinite(delta) && delta <= 2e-4 + 2e-5 * Math.abs(expected[i]),
              `${variant}/${M}/${N}/${K}/${recorded} at ${i}`);
          }
          assert.ok(actual.subarray(0, 4).every(value => value === -12345));
          assert.ok(actual.subarray(M * N + 4).every(value => value === -12345));
          const bits = new Uint32Array(actual.buffer);
          if (baseline) assert.deepEqual(bits, baseline, 'Rectangular tiling changed native F32 output bits');
          else baseline = bits;
          cases.push({ dtype, M, N, K, variant, recorded, maxAbs, bitwiseNativeParity: true });
          if (variant !== variants[0]) {
            await assert.rejects(runQ40Matmul(input, weights, M, N, K,
              { ...options, outputBuffer: input.buffer }), /alias|undersized|requires/);
            await assert.rejects(runQ40Matmul(input, weights, M, N, K,
              { ...options, bOffset: 1 }), /offset/);
          }
        }
      }
    }
  }
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ passed: true, cases: cases.length, dtypes: Object.keys(FORMATS), skipped: [...skipped], errors,
    scope: 'Native GGUF (Q4_0/Q4_1/Q5_0/Q8_0/Q6_K) rectangular prefill CPU reference, bit parity, offsets, tails and immediate/recorded execution' }));
} finally {
  await device.queue.onSubmittedWorkDone();
  for (const buffer of owned) releaseBuffer(buffer);
  destroyDevice(); await releaseNodeWebGPU();
}
