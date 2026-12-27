import assert from 'node:assert/strict';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, destroyDevice } from '../../src/gpu/device.js';
import { runAttention } from '../../src/gpu/kernels/attention.js';
import { createTensor } from '../../src/gpu/tensor.js';
import { readBuffer } from '../../src/memory/buffer-pool.js';

// A model that is not causal sees the keys less than slidingWindow positions before and after each
// query. Checked against the arithmetic written out, and against windows one position off.
const probe = await probeNodeGPU();
if (!probe.ready) {
  console.log(`attention-two-sided-window: skipped (${probe.reason})`);
  process.exit(0);
}
const [HEADS, KV_HEADS, DIM, SCALE] = [4, 1, 64, 1 / 8];
const device = getDevice();
const owned = [];
let seed = 7;
const random = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 1073741824 - 1; };
function tensor(shape) {
  const data = Float32Array.from({ length: shape.reduce((a, b) => a * b, 1) }, random);
  const buffer = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buffer, 0, data);
  owned.push(buffer);
  return { data, gpu: createTensor(buffer, 'f32', shape) };
}
const kernelPath = (kernel) => {
  const steps = [{ op: 'attention', kernel, entry: 'main' }];
  return { activationDtype: 'f32', kvDtype: 'f32', prefill: { steps }, decode: { steps } };
};
async function run(q, k, v, tokens, slidingWindow, kernel = 'attention_small_two_sided.wgsl') {
  const output = await runAttention(q.gpu, k.gpu, v.gpu, null, HEADS, DIM, {
    seqLen: tokens, kvLen: tokens, numKVHeads: KV_HEADS, scale: SCALE, causal: false, startPos: 0, slidingWindow,
    kernelPath: kernelPath(kernel),
  });
  owned.push(output.buffer);
  return new Float32Array(await readBuffer(output.buffer, tokens * HEADS * DIM * 4));
}
function expected(q, k, v, tokens, sees) {
  const out = new Float32Array(tokens * HEADS * DIM);
  for (let t = 0; t < tokens; t += 1) for (let h = 0; h < HEADS; h += 1) {
    const row = (t * HEADS + h) * DIM;
    const keys = Array.from({ length: tokens }, (_, key) => key).filter((key) => sees(t, key));
    const scores = keys.map((key) => {
      let dot = 0;
      for (let d = 0; d < DIM; d += 1) dot += q.data[row + d] * k.data[key * DIM + d];
      return dot * SCALE;
    });
    const top = Math.max(...scores);
    const weights = scores.map((score) => Math.exp(score - top));
    const total = weights.reduce((a, b) => a + b, 0);
    keys.forEach((key, i) => { for (let d = 0; d < DIM; d += 1) out[row + d] += (weights[i] / total) * v.data[key * DIM + d]; });
  }
  return out;
}
const furthest = (a, b) => a.reduce((max, value, i) => Math.max(max, Math.abs(value - b[i])), 0);
const within = (window) => (query, key) => Math.abs(query - key) < window;

try {
  // 1 token runs the decode graph; 70 tokens cross the shader's 32-token blocks.
  for (const tokens of [1, 9, 70]) {
    const [q, k, v] = [tensor([tokens, HEADS, DIM]), tensor([tokens, KV_HEADS, DIM]), tensor([tokens, KV_HEADS, DIM])];
    for (const window of [1, 5, 33, tokens + 1, 0]) {
      const actual = await run(q, k, v, tokens, window);
      const sees = window === 0 ? () => true : within(window);
      const distance = furthest(actual, expected(q, k, v, tokens, sees));
      assert.ok(distance < 1e-4, `${tokens} tokens, window ${window}: ${distance}`);
      if (tokens === 70 && window > 1 && window < tokens) {
        for (const [name, other] of [['one less', within(window - 1)], ['one more', within(window + 1)],
          ['backwards only', (query, key) => key > query - window]]) {
          assert.ok(furthest(actual, expected(q, k, v, tokens, other)) > 1e-2, `window ${window} is not told from ${name}`);
        }
      }
    }
  }
  const [q, k, v] = [tensor([9, HEADS, DIM]), tensor([9, KV_HEADS, DIM]), tensor([9, KV_HEADS, DIM])];
  await assert.rejects(() => run(q, k, v, 9, 5, 'attention_small.wgsl'), /"prefill_small" can cut a sliding window only behind the query/);
  console.log('attention-two-sided-window: ok');
} finally {
  for (const buffer of owned) buffer.destroy();
  destroyDevice();
}
