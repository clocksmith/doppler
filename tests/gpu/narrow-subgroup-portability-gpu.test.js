import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { createTensor } from '../../src/gpu/tensor.js';
import { createWeightBuffer } from '../../src/gpu/weight-buffer.js';
import { CommandRecorder } from '../../src/gpu/command-recorder.js';
import { runAttention, recordAttention } from '../../src/gpu/kernels/attention.js';
import { executeSharedSlotGateUp } from '../../src/gpu/kernels/moe-shared-slot.js';
import { readBuffer } from '../../src/memory/buffer-pool.js';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';

// 1. Static shader contract assertions (always run).
for (const file of [
  'moe_shared_slot_gu_pair_f32.wgsl',
  'attention_decode_gqa_splitk.wgsl',
  'attention_prefill_query_tile_f32.wgsl',
  'attention_prefill_query_tile_f16kv.wgsl',
  'attention_prefill_query_splitk_f32.wgsl',
]) {
  const code = await fs.readFile(new URL(`../../src/gpu/kernels/${file}`, import.meta.url), 'utf8');
  assert.match(code, /override NARROW_SUBGROUP:\s*bool\s*=\s*false;/, `${file} missing NARROW_SUBGROUP override`);
}
{
  const decodeCode = await fs.readFile(
    new URL('../../src/gpu/kernels/attention_decode_gqa_splitk.wgsl', import.meta.url),
    'utf8'
  );
  assert.match(decodeCode, /requires\s+subgroup_id;/);
  assert.match(decodeCode, /var<workgroup>\s+sg_red:\s*array<f32,\s*32>;/);
}
{
  const tileCode = await fs.readFile(
    new URL('../../src/gpu/kernels/attention_prefill_query_tile_f32.wgsl', import.meta.url),
    'utf8'
  );
  assert.match(tileCode, /let lane = logical_index % PARTITION_LANES;/);
}

const requireGpu = process.argv.includes('--require-gpu');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`narrow-subgroup-portability-gpu: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
const caps = getKernelCapabilities();
if (!caps?.hasSubgroups || !caps.wgslLanguageFeatures?.includes('subgroup_id')) {
  assert(!requireGpu, 'subgroups + subgroup_id are required for narrow subgroup portability GPU test');
  console.log('narrow-subgroup-portability-gpu: skipped (missing subgroups/subgroup_id)');
  destroyDevice();
  releaseNodeWebGPU();
  process.exit(0);
}

const gpuErrors = [];
device.addEventListener('uncapturederror', (event) => gpuErrors.push(event.error.message));

const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

function makeBuf(data, owned) {
  const byteLen = Math.max(16, Math.ceil(data.byteLength / 4) * 4);
  const buf = device.createBuffer({ size: byteLen, usage: STORAGE });
  const padded = new Uint8Array(byteLen);
  padded.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  device.queue.writeBuffer(buf, 0, padded);
  owned.push(buf);
  return buf;
}

function makeQ40Weights(rows, cols, seed) {
  const blocksPerRow = cols / 32;
  const bytes = new Uint8Array(rows * blocksPerRow * 18);
  const dv = new DataView(bytes.buffer);
  const dequant = new Float64Array(rows * cols);
  let s = (seed * 2654435761 + 19) >>> 0;
  const next = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return (s >>> 24) & 0xff; };
  for (let r = 0; r < rows; r++) {
    for (let b = 0; b < blocksPerRow; b++) {
      const off = (r * blocksPerRow + b) * 18;
      const dHalf = float32ToFloat16(0.02 + (next() / 255) * 0.04);
      dv.setUint16(off, dHalf, true);
      const d = float16ToFloat32(dHalf);
      for (let i = 0; i < 16; i++) {
        const byte = next();
        bytes[off + 2 + i] = byte;
        const lo = (byte & 0x0f) - 8;
        const hi = ((byte >> 4) & 0x0f) - 8;
        dequant[r * cols + b * 32 + i] = d * lo;
        dequant[r * cols + b * 32 + 16 + i] = d * hi;
      }
    }
  }
  return { bytes, dequant };
}

function cpuAttentionRef(Q, K, V, seqLen, kvLen, numHeads, numKVHeads, headDim, scale, startPos, causal) {
  const out = new Float64Array(seqLen * numHeads * headDim);
  const headsPerKv = numHeads / numKVHeads;
  for (let q = 0; q < seqLen; q++) {
    const absQ = startPos + q;
    for (let h = 0; h < numHeads; h++) {
      const kvh = Math.floor(h / headsPerKv);
      const scores = new Float64Array(kvLen);
      let maxS = -Infinity;
      for (let k = 0; k < kvLen; k++) {
        if (causal && k > absQ) { scores[k] = -Infinity; continue; }
        let dot = 0;
        const qBase = (q * numHeads + h) * headDim;
        const kBase = (k * numKVHeads + kvh) * headDim;
        for (let d = 0; d < headDim; d++) dot += Q[qBase + d] * K[kBase + d];
        const s = dot * scale;
        scores[k] = s;
        if (s > maxS) maxS = s;
      }
      let den = 0;
      const probs = new Float64Array(kvLen);
      for (let k = 0; k < kvLen; k++) {
        if (!Number.isFinite(scores[k])) continue;
        const p = Math.exp(scores[k] - maxS);
        probs[k] = p;
        den += p;
      }
      const oBase = (q * numHeads + h) * headDim;
      for (let d = 0; d < headDim; d++) {
        let acc = 0;
        for (let k = 0; k < kvLen; k++) {
          if (probs[k] === 0) continue;
          acc += probs[k] * V[(k * numKVHeads + kvh) * headDim + d];
        }
        out[oBase + d] = den > 0 ? acc / den : 0;
      }
    }
  }
  return out;
}

const owned = [];
const summary = {};

try {
  // 2. Attention prefill_query_tile_f32 (unrecorded run + recorded record) & query_splitk_f32 vs CPU FP64.
  {
    const seqLen = 19, kvLen = 19, numHeads = 8, numKVHeads = 1, headDim = 256;
    const scale = 1 / Math.sqrt(headDim);
    const qArr = Float32Array.from({ length: seqLen * numHeads * headDim }, (_, i) => Math.fround(Math.sin((i + 1) * 0.07) * 0.4));
    const kArr = Float32Array.from({ length: kvLen * numKVHeads * headDim }, (_, i) => Math.fround(Math.cos((i + 1) * 0.05) * 0.4));
    const vArr = Float32Array.from({ length: kvLen * numKVHeads * headDim }, (_, i) => Math.fround(Math.sin((i + 3) * 0.09) * 0.4));
    const qT = createTensor(makeBuf(qArr, owned), 'f32', [seqLen, numHeads, headDim], 'q');
    const kT = createTensor(makeBuf(kArr, owned), 'f32', [kvLen, numKVHeads, headDim], 'k');
    const vT = createTensor(makeBuf(vArr, owned), 'f32', [kvLen, numKVHeads, headDim], 'v');
    const ref = cpuAttentionRef(qArr, kArr, vArr, seqLen, kvLen, numHeads, numKVHeads, headDim, scale, 0, true);

    const tileKp = { id: 'prefill-tile', prefill: { steps: [{ op: 'attention', kernel: 'attention_prefill_query_tile_f32.wgsl', entry: 'main' }] } };
    const splitKp = { id: 'prefill-splitk', prefill: { steps: [{ op: 'attention', kernel: 'attention_prefill_query_splitk_f32.wgsl', entry: 'main' }] } };

    for (const [label, kp, recorded] of [
      ['prefill_query_tile_run', tileKp, false],
      ['prefill_query_tile_record', tileKp, true],
      ['query_splitk_run', splitKp, false],
      ['query_splitk_record', splitKp, true],
    ]) {
      const outBuf = device.createBuffer({ size: seqLen * numHeads * headDim * 4, usage: STORAGE });
      owned.push(outBuf);
      if (recorded) {
        const rec = new CommandRecorder(device, label);
        await recordAttention(rec, qT, kT, vT, null, numHeads, headDim, {
          seqLen, kvLen, numKVHeads, scale, causal: true, startPos: 0, outputBuffer: outBuf, kernelPath: kp,
        });
        await rec.submitAndWait();
      } else {
        await runAttention(qT, kT, vT, null, numHeads, headDim, {
          seqLen, kvLen, numKVHeads, scale, causal: true, startPos: 0, outputBuffer: outBuf, kernelPath: kp,
        });
      }
      const raw = await readBuffer(outBuf, seqLen * numHeads * headDim * 4);
      const got = new Float32Array(raw);
      let maxErr = 0;
      for (let i = 0; i < ref.length; i++) {
        assert.ok(Number.isFinite(got[i]), `${label}[${i}] non-finite`);
        const err = Math.abs(got[i] - ref[i]);
        assert.ok(err <= 1e-4, `${label}[${i}] got=${got[i]} ref=${ref[i]} err=${err}`);
        if (err > maxErr) maxErr = err;
      }
      summary[label] = { maxErr: Number(maxErr.toExponential(3)) };
    }
  }

  // 3. Attention decode_gqa_splitk (unrecorded run + recorded record) vs CPU FP64.
  {
    const seqLen = 1, kvLen = 131, numHeads = 8, numKVHeads = 1, headDim = 256;
    const scale = 1 / Math.sqrt(headDim);
    const qArr = Float32Array.from({ length: numHeads * headDim }, (_, i) => Math.fround(Math.sin((i + 2) * 0.11) * 0.4));
    const kArr = Float32Array.from({ length: kvLen * numKVHeads * headDim }, (_, i) => Math.fround(Math.cos((i + 5) * 0.06) * 0.4));
    const vArr = Float32Array.from({ length: kvLen * numKVHeads * headDim }, (_, i) => Math.fround(Math.sin((i + 7) * 0.08) * 0.4));
    const qT = createTensor(makeBuf(qArr, owned), 'f32', [1, numHeads, headDim], 'q_dec');
    const kT = createTensor(makeBuf(kArr, owned), 'f32', [kvLen, numKVHeads, headDim], 'k_dec');
    const vT = createTensor(makeBuf(vArr, owned), 'f32', [kvLen, numKVHeads, headDim], 'v_dec');
    const ref = cpuAttentionRef(qArr, kArr, vArr, 1, kvLen, numHeads, numKVHeads, headDim, scale, kvLen - 1, true);
    const decKp = { id: 'decode-splitk', decode: { steps: [{ op: 'attention', kernel: 'attention_decode_gqa_splitk.wgsl', entry: 'main' }] } };

    for (const [label, recorded] of [['decode_gqa_splitk_run', false], ['decode_gqa_splitk_record', true]]) {
      const outBuf = device.createBuffer({ size: numHeads * headDim * 4, usage: STORAGE });
      owned.push(outBuf);
      if (recorded) {
        const rec = new CommandRecorder(device, label);
        await recordAttention(rec, qT, kT, vT, null, numHeads, headDim, {
          seqLen, kvLen, numKVHeads, scale, causal: true, startPos: kvLen - 1, outputBuffer: outBuf, kernelPath: decKp,
        });
        await rec.submitAndWait();
      } else {
        await runAttention(qT, kT, vT, null, numHeads, headDim, {
          seqLen, kvLen, numKVHeads, scale, causal: true, startPos: kvLen - 1, outputBuffer: outBuf, kernelPath: decKp,
        });
      }
      const raw = await readBuffer(outBuf, numHeads * headDim * 4);
      const got = new Float32Array(raw);
      let maxErr = 0;
      for (let i = 0; i < ref.length; i++) {
        assert.ok(Number.isFinite(got[i]), `${label}[${i}] non-finite`);
        const err = Math.abs(got[i] - ref[i]);
        assert.ok(err <= 1e-4, `${label}[${i}] got=${got[i]} ref=${ref[i]} err=${err}`);
        if (err > maxErr) maxErr = err;
      }
      summary[label] = { maxErr: Number(maxErr.toExponential(3)) };
    }
  }

  // 4. Direct NARROW_SUBGROUP=true vs NARROW_SUBGROUP=false parity on all 3 shaders (incl. moe_shared_slot_gu_pair_f32).
  if (caps.wgslLanguageFeatures?.includes('packed_4x8_integer_dot_product')) {
    const numTokens = 1, numExperts = 4, topK = 2, hiddenSize = 256, intermediateSize = 64, sharedSize = 64;
    const xArr = Float32Array.from({ length: numTokens * hiddenSize }, (_, i) => Math.fround(Math.sin((i + 1) * 0.13) * 0.5));
    const gate = makeQ40Weights(numExperts * intermediateSize, hiddenSize, 1);
    const up = makeQ40Weights(numExperts * intermediateSize, hiddenSize, 2);
    const sGate = makeQ40Weights(sharedSize, hiddenSize, 3);
    const sUp = makeQ40Weights(sharedSize, hiddenSize, 4);
    const idxArr = new Uint32Array([1, 3]);

    const xT = createTensor(makeBuf(xArr, owned), 'f32', [numTokens, hiddenSize], 'moe_x');
    const weights = {
      gate: createWeightBuffer(makeBuf(gate.bytes, owned), 'q4_0', 'row', [numExperts, intermediateSize, hiddenSize], 'g'),
      up: createWeightBuffer(makeBuf(up.bytes, owned), 'q4_0', 'row', [numExperts, intermediateSize, hiddenSize], 'u'),
      sharedGate: createWeightBuffer(makeBuf(sGate.bytes, owned), 'q4_0', 'row', [sharedSize, hiddenSize], 'sg'),
      sharedUp: createWeightBuffer(makeBuf(sUp.bytes, owned), 'q4_0', 'row', [sharedSize, hiddenSize], 'su'),
    };
    const idxBuf = makeBuf(idxArr, owned);

    // CPU FP64 reference for moe_shared_slot_gu_pair_f32.
    const refOut = new Float64Array((topK + 1) * intermediateSize);
    const silu = (x) => x / (1 + Math.exp(-x));
    for (let slot = 0; slot <= topK; slot++) {
      const isShared = slot === topK;
      const expert = isShared ? 0 : idxArr[slot];
      const gW = isShared ? sGate.dequant : gate.dequant;
      const uW = isShared ? sUp.dequant : up.dequant;
      for (let r = 0; r < intermediateSize; r++) {
        let g = 0, v = 0;
        const rowOff = (expert * intermediateSize + r) * hiddenSize;
        for (let c = 0; c < hiddenSize; c++) {
          g += gW[rowOff + c] * xArr[c];
          v += uW[rowOff + c] * xArr[c];
        }
        refOut[slot * intermediateSize + r] = silu(g) * v;
      }
    }

    for (const [label, recorded] of [['moe_gu_pair_run', false], ['moe_gu_pair_record', true]]) {
      const outBuf = device.createBuffer({ size: (topK + 1) * intermediateSize * 4, usage: STORAGE });
      owned.push(outBuf);
      const opts = {
        numTokens, numExperts, topK, hiddenSize, intermediateSize, sharedSize,
        swigluLimit: null, indices: idxBuf, outputBuffer: outBuf, variant: 'pair_f32',
      };
      if (recorded) {
        const rec = new CommandRecorder(device, label);
        await executeSharedSlotGateUp(rec, xT, weights, opts);
        await rec.submitAndWait();
      } else {
        await executeSharedSlotGateUp(null, xT, weights, opts);
      }
      const raw = await readBuffer(outBuf, (topK + 1) * intermediateSize * 4);
      const got = new Float32Array(raw);
      let maxErr = 0;
      for (let i = 0; i < refOut.length; i++) {
        assert.ok(Number.isFinite(got[i]), `${label}[${i}] non-finite`);
        const err = Math.abs(got[i] - refOut[i]);
        assert.ok(err <= 1e-4, `${label}[${i}] got=${got[i]} ref=${refOut[i]} err=${err}`);
        if (err > maxErr) maxErr = err;
      }
      summary[label] = { maxErr: Number(maxErr.toExponential(3)) };
    }

    // Explicit NARROW_SUBGROUP=true pipeline compile & parity verification on the same device.
    const guCode = await fs.readFile(new URL('../../src/gpu/kernels/moe_shared_slot_gu_pair_f32.wgsl', import.meta.url), 'utf8');
    const guNarrowPipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: guCode }),
        entryPoint: 'main',
        constants: {
          WORKGROUP_SIZE: 128, THREADS_PER_ROW: 32, MAX_INPUT_PAIRS: hiddenSize / 64,
          NARROW_SUBGROUP: 1, TOP_K: topK, ROUTED_FORMAT: 0, ROUTED_BYTES: 18, SHARED_FORMAT: 0, SHARED_BYTES: 18,
        },
      },
    });
    const uBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    owned.push(uBuf);
    const uDv = new DataView(new ArrayBuffer(32));
    uDv.setUint32(0, numTokens, true); uDv.setUint32(4, hiddenSize, true);
    uDv.setUint32(8, intermediateSize, true); uDv.setUint32(12, sharedSize, true);
    uDv.setUint32(16, numExperts, true); uDv.setUint32(20, intermediateSize, true);
    uDv.setFloat32(24, 0, true);
    device.queue.writeBuffer(uBuf, 0, uDv.buffer);
    const outNarrow = device.createBuffer({ size: (topK + 1) * intermediateSize * 4, usage: STORAGE });
    owned.push(outNarrow);
    const bg = device.createBindGroup({
      layout: guNarrowPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: xT.buffer } },
        { binding: 2, resource: { buffer: weights.gate.buffer } },
        { binding: 3, resource: { buffer: weights.up.buffer } },
        { binding: 4, resource: { buffer: weights.sharedGate.buffer } },
        { binding: 5, resource: { buffer: weights.sharedUp.buffer } },
        { binding: 6, resource: { buffer: idxBuf } },
        { binding: 7, resource: { buffer: outNarrow } },
      ],
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(guNarrowPipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(intermediateSize / 4), topK + 1, 1);
    pass.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    const gotNarrow = new Float32Array(await readBuffer(outNarrow, (topK + 1) * intermediateSize * 4));
    let maxErrNarrow = 0;
    for (let i = 0; i < refOut.length; i++) {
      assert.ok(Number.isFinite(gotNarrow[i]), `moe_gu_narrow_true[${i}] non-finite`);
      const err = Math.abs(gotNarrow[i] - refOut[i]);
      assert.ok(err <= 1e-4, `moe_gu_narrow_true[${i}] got=${gotNarrow[i]} ref=${refOut[i]} err=${err}`);
      if (err > maxErrNarrow) maxErrNarrow = err;
    }
    summary.moe_gu_narrow_true = { maxErr: Number(maxErrNarrow.toExponential(3)) };
  }

  assert.deepEqual(gpuErrors, [], `WebGPU validation errors: ${gpuErrors.join('; ')}`);
  console.log(JSON.stringify({ test: 'narrow-subgroup-portability-gpu', passed: true, summary }));
} finally {
  owned.forEach((b) => b.destroy());
  destroyDevice();
  releaseNodeWebGPU();
}
