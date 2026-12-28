import assert from 'node:assert/strict';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, destroyDevice } from '../../src/gpu/device.js';
import { acquireBuffer, releaseBuffer, uploadData, readBuffer } from '../../src/memory/buffer-pool.js';
import { createTensor } from '../../src/gpu/tensor.js';
import { createCommandRecorder } from '../../src/gpu/command-recorder.js';

// The decode kernel that splits the keys over 64 workgroups and joins the parts in a second pass, as the
// library dispatches both, against the same attention in 64-bit floats. A part holds 64 keys up to 4,096
// keys and 128 from there on, so 65 keys fill the second part and 4,097 change the size.
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready || !getDevice().features.has('subgroups')) {
  console.log(`attention-decode-splitk: skipped (${probe.reason ?? 'no subgroups'})`);
  process.exit(0);
}
const { runAttention, recordAttention } = await import('../../src/gpu/kernels/attention.js');
const device = getDevice();
const errors = [];
device.addEventListener('uncapturederror', (event) => errors.push(event.error.message));
const step = { op: 'attention', kernel: 'attention_decode_gqa_splitk.wgsl', entry: 'main' };
const kernelPath = { id: 'splitk_reference', activationDtype: 'f32', kvDtype: 'f32', prefill: { steps: [step] }, decode: { steps: [step] } };
const [D, H, KV] = [256, 16, 2];
const scale = 1 / 16;
let seed = 7;
const noise = () => { seed = (seed * 48271) % 2147483647; return (seed / 2147483647) * 2 - 1; };

// `ahead`: the score of one key above all the others, which are equal; its value is -1 and theirs are
// around 1. Without it the scores reach about 10.
function inputs(keys, ahead, leading) {
  const q = Float32Array.from({ length: H * D }, ahead ? () => 1 : noise);
  const k = new Float32Array(keys * KV * D);
  const v = new Float32Array(keys * KV * D);
  for (let row = 0; row < keys * KV; row += 1) {
    const leads = Math.floor(row / KV) === leading;
    for (let d = 0; d < D; d += 1) {
      k[row * D + d] = ahead ? (leads ? ahead / (D * scale) : 0) : 4 * noise();
      v[row * D + d] = ahead ? (leads ? -1 : 1 + noise() / 4) : noise();
    }
  }
  return { q, k, v };
}

function attention({ q, k, v }, keys) {
  const wanted = new Float64Array(H * D);
  const scores = new Float64Array(keys);
  for (let head = 0; head < H; head += 1) {
    const kvHead = Math.floor(head / (H / KV));
    const rowOf = (key) => (key * KV + kvHead) * D;
    let largest = -Infinity;
    for (let key = 0; key < keys; key += 1) {
      scores[key] = 0;
      for (let d = 0; d < D; d += 1) scores[key] += q[head * D + d] * k[rowOf(key) + d] * scale;
      largest = Math.max(largest, scores[key]);
    }
    let sum = 0;
    for (let key = 0; key < keys; key += 1) {
      const weight = Math.exp(scores[key] - largest);
      sum += weight;
      for (let d = 0; d < D; d += 1) wanted[head * D + d] += weight * v[rowOf(key) + d];
    }
    for (let d = 0; d < D; d += 1) wanted[head * D + d] /= sum;
  }
  return wanted;
}

const failures = [];
try {
  for (const keys of [1, 64, 65, 1000, 4096, 4097, 8192]) {
    for (const [ahead, leading] of [[0, 0], [8, 0], [8, keys - 1]]) {
      const data = inputs(keys, ahead, leading);
      const wanted = attention(data, keys);
      const largest = wanted.reduce((most, value) => Math.max(most, Math.abs(value)), 0);
      const owned = [data.q, data.k, data.v].map((values) => {
        const buffer = acquireBuffer(values.byteLength);
        uploadData(buffer, values);
        return buffer;
      });
      const [query, key, value] = [[1, H, D], [keys, KV, D], [keys, KV, D]].map((shape, i) => createTensor(owned[i], 'f32', shape));
      for (const recorded of [false, true]) {
        const outputBuffer = acquireBuffer(H * D * 4);
        const args = [query, key, value, null, H, D, { seqLen: 1, kvLen: keys, numKVHeads: KV, causal: true, startPos: keys - 1,
          scale, kernelPath, kvLayout: 'contiguous', slidingWindow: 0, attnSoftcap: 0, kvStart: 0, outputBuffer, kvLenBuffer: null }];
        if (recorded) {
          const recorder = createCommandRecorder('splitk_reference');
          await recordAttention(recorder, ...args);
          await recorder.submitAndWait();
        } else {
          await runAttention(...args);
        }
        const got = new Float32Array(await readBuffer(outputBuffer, H * D * 4));
        releaseBuffer(outputBuffer);
        const off = wanted.reduce((most, x, i) => Math.max(most, Number.isFinite(got[i]) ? Math.abs(x - got[i]) : Infinity), 0) / largest;
        if (!(off <= 2e-5)) failures.push(`${keys} keys, ahead ${ahead} at ${leading}, ${recorded ? 'recorded' : 'run'}: off by ${off.toExponential(2)} of the largest output`);
      }
      owned.forEach((buffer) => releaseBuffer(buffer));
    }
  }
  assert.deepEqual(errors, []);
  assert.deepEqual(failures, []);
  console.log('attention-decode-splitk: ok');
} finally {
  destroyDevice();
}
