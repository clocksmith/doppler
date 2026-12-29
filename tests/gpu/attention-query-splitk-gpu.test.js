import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { acquireBuffer, releaseBuffer, uploadData, readBuffer, getBufferPool } from '../../src/memory/buffer-pool.js';
import { createTensor } from '../../src/gpu/tensor.js';
import { createCommandRecorder } from '../../src/gpu/command-recorder.js';
import { runAttention, recordAttention } from '../../src/gpu/kernels/attention.js';

const EMPTY_SPLIT_M = Math.fround(-3.402823e+38);
const TAIL_CANARY = -12345;
function makePoisonedOutput(liveCount, tail = 4) {
  const values = new Float32Array(liveCount + tail);
  values.fill(Number.NaN, 0, liveCount);
  values.fill(TAIL_CANARY, liveCount);
  return values;
}

assert.ok((await probeNodeGPU({ installFileFetchShim: true })).ready);
const device = getDevice(), owned = [], errors = [], cases = [];
device.addEventListener('uncapturederror', event => errors.push(event.error.message));
const path = { id: 'query_splitk_operator', activationDtype: 'f32', kvDtype: 'f32' };
const step = { op: 'attention', kernel: 'attention_prefill_query_splitk_f32.wgsl', entry: 'main' };
path.prefill = { steps: [step] }; path.decode = { steps: [step] };
const upload = values => {
  const buffer = acquireBuffer(Math.max(16, values.byteLength)); owned.push(buffer); uploadData(buffer, values); return buffer;
};
try {
  for (const [T, S, H, KV] of [
    [1, 1, 2, 1], [4, 4, 6, 1], [3, 31, 6, 1], [4, 173, 6, 1], [4, 2303, 24, 4],
    [9, 41, 8, 1], [17, 65, 8, 2], [9, 255, 16, 2], [9, 256, 16, 2], [17, 257, 16, 2],
  ]) {
    const D = 256, start = S - T, amplitude = (S === 173 || S === 257) ? 2 : 0.125;
    const q = Float32Array.from({ length: T * H * D }, (_, i) => Math.sin(i * 0.17) * amplitude);
    const k = Float32Array.from({ length: S * KV * D }, (_, i) => Math.cos(i * 0.13) * amplitude);
    const v = Float32Array.from({ length: k.length }, (_, i) => Math.sin(i * 0.11) * 0.25);
    const Q = createTensor(upload(q), 'f32', [T, H, D]);
    const K = createTensor(upload(k), 'f32', [S, KV, D]);
    const V = createTensor(upload(v), 'f32', [S, KV, D]);
    // Independent double-precision masked softmax reference, integral GQA including ratio six.
    const expected = new Float32Array(q.length);
    for (let row = 0; row < T; row++) for (let head = 0; head < H; head++) {
      const keys = start + row + 1, kvHead = Math.floor(head / (H / KV));
      const scores = new Float64Array(keys); let maximum = -Infinity, denominator = 0;
      for (let key = 0; key < keys; key++) {
        let dot = 0;
        for (let d = 0; d < D; d++) dot += q[(row * H + head) * D + d] * k[(key * KV + kvHead) * D + d];
        scores[key] = dot / 16; maximum = Math.max(maximum, scores[key]);
      }
      for (let key = 0; key < keys; key++) denominator += (scores[key] = Math.exp(scores[key] - maximum));
      for (let d = 0; d < D; d++) {
        let value = 0;
        for (let key = 0; key < keys; key++) value += scores[key] * v[(key * KV + kvHead) * D + d];
        expected[(row * H + head) * D + d] = value / denominator;
      }
    }
    for (const recorded of [false, true]) for (const gpuLength of [false, true]) {
      const recorder = recorded ? createCommandRecorder('query_splitk_reference') : null;
      const out = upload(makePoisonedOutput(q.length));
      const options = { seqLen: T, kvLen: S, numKVHeads: KV, causal: true, startPos: start,
        kernelPath: path, outputBuffer: out, slidingWindow: gpuLength ? null : 0, kvLenBuffer: gpuLength ? upload(new Uint32Array([S])) : null };
      try {
        if (recorder) { await recordAttention(recorder, Q, K, V, null, H, D, options); await recorder.submitAndWait(); }
        else await runAttention(Q, K, V, null, H, D, options);
        const actual = new Float32Array(await readBuffer(out, (q.length + 4) * 4)); let maxAbs = 0;
        for (let i = 0; i < expected.length; i++) {
          const delta = Math.abs(actual[i] - expected[i]); maxAbs = Math.max(maxAbs, delta);
          assert.ok(Number.isFinite(delta) && delta <= 1e-6 + 1e-5 * Math.abs(expected[i]), `${T}/${S}/${H}/${i}: ${delta}`);
        }
        for (let i = q.length; i < actual.length; i++) assert.equal(actual[i], TAIL_CANARY);
        cases.push({ T, S, H, KV, recorded, gpuLength, maxAbs });
      } finally { await recorder?.abort(); }
    }
    if (T === 3) {
      const borrowed = upload(new Float32Array(q.length));
      for (const recorded of [false, true]) for (const failAt of [1, 2]) for (const supplied of [null, borrowed]) {
        const before = getBufferPool().getStats().resources.active.bytes;
        const create = device.createBindGroup; let calls = 0;
        const recorder = recorded ? createCommandRecorder('query_splitk_failure') : null;
        device.createBindGroup = function(descriptor) {
          if (++calls === failAt) throw new Error('injected split-K binding failure');
          return create.call(this, descriptor);
        };
        try {
          const options = { seqLen: T, kvLen: S, numKVHeads: KV, causal: true, startPos: start,
            kernelPath: path, outputBuffer: supplied };
          await assert.rejects(recorded ? recordAttention(recorder, Q, K, V, null, H, D, options)
            : runAttention(Q, K, V, null, H, D, options), /injected split-K binding failure/);
        } finally { device.createBindGroup = create; await recorder?.abort(); }
        assert.equal(getBufferPool().getStats().resources.active.bytes, before, 'failure releases owned buffers and retains borrowed output');
      }
    }
    for (const patch of [{ slidingWindow: 8 }, { attnSoftcap: 1 }, { causal: false }, { bidirectionalSpanLength: 1 }, { outputBuffer: Q.buffer }]) {
      await assert.rejects(runAttention(Q, K, V, null, H, D, { seqLen: T, kvLen: S, numKVHeads: KV,
        causal: true, startPos: start, kernelPath: path, ...patch }));
    }
  }
  // Direct empty-split partial contract: stale NaN partials must be overwritten with exact 0.0 acc/l and sentinel m.
  {
    const D = 256, T = 5, S = 17, H = 2, KV = 1, QUERY_TILE = 8, KV_SPLITS = 4;
    const code = await fs.readFile(new URL('../../src/gpu/kernels/attention_prefill_query_splitk_f32.wgsl', import.meta.url), 'utf8');
    const narrowSubgroup = (getKernelCapabilities()?.adapterInfo?.subgroupMinSize ?? 32) < 32;
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code }),
        entryPoint: 'main',
        constants: { QUERY_TILE, KV_SPLITS, HEAD_DIM: D, WORKGROUP_SIZE: QUERY_TILE * 32, ...(narrowSubgroup ? { NARROW_SUBGROUP: 1 } : {}) },
      },
    });
    const uniformData = new ArrayBuffer(80);
    const u32 = new Uint32Array(uniformData), f32 = new Float32Array(uniformData);
    u32[0] = H; u32[1] = KV; u32[2] = D; u32[3] = S; u32[4] = T; f32[5] = 1 / Math.sqrt(D); u32[6] = 1; u32[7] = 0;
    const uniformBuf = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    try {
      device.queue.writeBuffer(uniformBuf, 0, uniformData);
      const qBuf = upload(Float32Array.from({ length: T * H * D }, (_, i) => Math.sin(i * 0.13) * 0.25));
      const kBuf = upload(Float32Array.from({ length: S * KV * D }, (_, i) => Math.cos(i * 0.11) * 0.25));
      const vBuf = upload(Float32Array.from({ length: S * KV * D }, (_, i) => Math.sin(i * 0.07) * 0.25));
      const statsCount = H * KV_SPLITS * QUERY_TILE;
      const partialAcc = upload(new Float32Array(statsCount * D).fill(Number.NaN));
      const partialM = upload(new Float32Array(statsCount).fill(Number.NaN));
      const partialL = upload(new Float32Array(statsCount).fill(Number.NaN));
      const kvLenBuf = upload(new Uint32Array([S]));
      const pageTableBuf = upload(new Uint32Array([0]));
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uniformBuf } },
          { binding: 1, resource: { buffer: qBuf } },
          { binding: 2, resource: { buffer: kBuf } },
          { binding: 3, resource: { buffer: vBuf } },
          { binding: 4, resource: { buffer: partialAcc } },
          { binding: 5, resource: { buffer: kvLenBuf } },
          { binding: 6, resource: { buffer: pageTableBuf } },
          { binding: 7, resource: { buffer: partialM } },
          { binding: 8, resource: { buffer: partialL } },
        ],
      });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(H, KV_SPLITS, 1);
      pass.end();
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      const accOut = new Float32Array(await readBuffer(partialAcc, statsCount * D * 4));
      const mOut = new Float32Array(await readBuffer(partialM, statsCount * 4));
      const lOut = new Float32Array(await readBuffer(partialL, statsCount * 4));
      for (let h = 0; h < H; h++) {
        for (let s = 0; s < KV_SPLITS; s++) {
          for (let row = 0; row < T; row++) {
            const idx = (h * KV_SPLITS + s) * QUERY_TILE + row;
            if (s === 0) {
              assert.ok(Number.isFinite(mOut[idx]) && mOut[idx] > EMPTY_SPLIT_M, `non-empty split m[${idx}]`);
              assert.ok(Number.isFinite(lOut[idx]) && lOut[idx] > 0, `non-empty split l[${idx}]`);
            } else {
              // startPos=0, T=5 -> causal_kv_end=5 <= split_length=16, so splits 1..3 are empty.
              assert.equal(mOut[idx], EMPTY_SPLIT_M, `empty split m[${idx}]`);
              assert.equal(lOut[idx], 0, `empty split l[${idx}]`);
              for (let d = 0; d < D; d++) {
                assert.equal(accOut[idx * D + d], 0, `empty split acc[${idx},${d}]`);
              }
            }
          }
        }
      }
      cases.push({ directEmptySplitContract: true, T, S, H, KV, KV_SPLITS });
    } finally {
      uniformBuf.destroy();
    }
  }
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ passed: true, cases, errors, adapter: getKernelCapabilities().adapterInfo,
    scope: 'F32 split-K attention operator reference, modes, GQA, tails and bounds; not full-model performance' }));
} finally {
  await device.queue.onSubmittedWorkDone();
  for (const buffer of owned) releaseBuffer(buffer);
  destroyDevice();
}
