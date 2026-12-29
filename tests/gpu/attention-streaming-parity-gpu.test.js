import assert from 'node:assert/strict';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { unifiedKernelWrapper } from '../../src/gpu/kernels/kernel-execution.js';
import { readBuffer } from '../../src/memory/buffer-pool.js';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';

const requireGpu = process.argv.includes('--require-gpu');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`attention-streaming-parity-gpu: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
const caps = getKernelCapabilities();
const gpuErrors = [];
device.addEventListener('uncapturederror', (event) => gpuErrors.push(event.error.message));

const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const CANARY_F32 = 3141.5;
const CANARY_U16 = float32ToFloat16(-88.5);
const CANARY_COUNT = 16;

function makeBuf(data, owned) {
  const byteLen = Math.max(16, Math.ceil(data.byteLength / 4) * 4);
  const buf = device.createBuffer({ size: byteLen, usage });
  const padded = new Uint8Array(byteLen);
  padded.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  device.queue.writeBuffer(buf, 0, padded);
  owned.push(buf);
  return buf;
}

function packF16(f32) {
  const u16 = new Uint16Array(Math.ceil(f32.length / 2) * 2);
  for (let i = 0; i < f32.length; i++) u16[i] = float32ToFloat16(f32[i]);
  return u16;
}

function roundToF16Values(f32) {
  const u16 = packF16(f32);
  return {
    u16,
    eff: Float32Array.from(f32, (_, i) => float16ToFloat32(u16[i])),
  };
}

function makePoisonedOut(count, isF16, owned, extraElems = 0) {
  const tailElems = extraElems + CANARY_COUNT;
  if (isF16) {
    const total = Math.ceil((count + tailElems) / 2) * 2;
    const arr = new Uint16Array(total);
    arr.fill(CANARY_U16);
    arr.fill(0x7e00, 0, count);
    return makeBuf(arr, owned);
  }
  const arr = new Float32Array(count + tailElems);
  arr.fill(Number.NaN, 0, count);
  arr.fill(CANARY_F32, count);
  return makeBuf(arr, owned);
}

function makeDistinctQKV(queryLen, physKvLen, numHeads, numKVHeads, headDim, seed = 1) {
  const q = new Float32Array(queryLen * numHeads * headDim);
  const k = new Float32Array(physKvLen * numKVHeads * headDim);
  const v = new Float32Array(physKvLen * numKVHeads * headDim);
  for (let i = 0; i < q.length; i++) {
    q[i] = Math.fround(Math.sin((i + 1) * 0.13 + seed) * 0.45);
  }
  for (let p = 0; p < physKvLen; p++) {
    for (let h = 0; h < numKVHeads; h++) {
      const sign = h % 2 === 0 ? 1 : -1;
      const base = (p * numKVHeads + h) * headDim;
      for (let d = 0; d < headDim; d++) {
        k[base + d] = Math.fround(sign * Math.cos((p * 7 + d * 3 + h * 11 + seed) * 0.17) * 0.45);
        v[base + d] = Math.fround(sign * (0.2 + Math.sin((p * 5 + d * 2 + h * 13 + seed) * 0.19) * 0.6));
      }
    }
  }
  return { q, k, v };
}

function attentionCpuF64(q, k, v, spec, pageTable) {
  const {
    numHeads, numKVHeads, headDim, effectiveSeqLen, queryLen, scale,
    isCausal, startPos, attnSoftcap, slidingWindow, kvStart, pageSize, kvLayout,
    bidirStart, bidirLen,
  } = spec;
  const headsPerKv = numHeads / numKVHeads;
  const out = new Float64Array(queryLen * numHeads * headDim);
  for (let qp = 0; qp < queryLen; qp++) {
    const absQ = qp + startPos;
    for (let h = 0; h < numHeads; h++) {
      const kvH = Math.floor(h / headsPerKv);
      const qOff = (qp * numHeads + h) * headDim;
      const scores = [];
      const physPositions = [];
      let maxScore = -Infinity;
      for (let kp = 0; kp < effectiveSeqLen; kp++) {
        const absK = kvStart + kp;
        let masked = false;
        if (isCausal && absK > absQ) {
          const inBidir = bidirLen > 0
            && absQ >= bidirStart && absQ < bidirStart + bidirLen
            && absK >= bidirStart && absK < bidirStart + bidirLen;
          if (!inBidir) masked = true;
        }
        if (!masked && slidingWindow > 0 && absQ >= slidingWindow && absK < absQ - slidingWindow + 1) {
          masked = true;
        }
        if (masked) continue;
        let phys = absK;
        if (kvLayout === 1 && slidingWindow > 0) {
          phys = absK % slidingWindow;
        } else if (kvLayout === 2) {
          const pageIdx = Math.floor(absK / pageSize);
          const inPage = absK - pageIdx * pageSize;
          phys = pageTable[pageIdx] * pageSize + inPage;
        }
        const kOff = (phys * numKVHeads + kvH) * headDim;
        let dot = 0;
        for (let d = 0; d < headDim; d++) dot += q[qOff + d] * k[kOff + d];
        let s = dot * scale;
        if (attnSoftcap > 0) s = Math.tanh(s / attnSoftcap) * attnSoftcap;
        scores.push(s);
        physPositions.push(phys);
        if (s > maxScore) maxScore = s;
      }
      const outOff = qOff;
      if (scores.length === 0) {
        out.fill(0, outOff, outOff + headDim);
        continue;
      }
      let sum = 0;
      const weights = new Float64Array(scores.length);
      for (let i = 0; i < scores.length; i++) {
        const w = Math.exp(scores[i] - maxScore);
        weights[i] = w;
        sum += w;
      }
      if (sum <= 0) {
        out.fill(0, outOff, outOff + headDim);
        continue;
      }
      for (let d = 0; d < headDim; d++) {
        let acc = 0;
        for (let i = 0; i < scores.length; i++) {
          const vOff = (physPositions[i] * numKVHeads + kvH) * headDim;
          acc += weights[i] * v[vOff + d];
        }
        out[outOff + d] = acc / sum;
      }
    }
  }
  return out;
}

async function runStreamingCase({
  variant,
  q,
  k,
  v,
  spec,
  wg = 64,
  overDispatch = 0,
  pageTable = new Uint32Array([0]),
  kvLenBufVal = spec.effectiveSeqLen,
  absTol = 1e-5,
  relTol = 1e-4,
  exactZero = false,
  label,
}) {
  const owned = [];
  try {
    const isF16Out = variant.endsWith('_f16');
    const isF16KV = isF16Out || variant.endsWith('_f16kv');
    const qPacked = isF16Out ? roundToF16Values(q) : null;
    const kPacked = isF16KV ? roundToF16Values(k) : null;
    const vPacked = isF16KV ? roundToF16Values(v) : null;
    const qEff = qPacked ? qPacked.eff : q;
    const kEff = kPacked ? kPacked.eff : k;
    const vEff = vPacked ? vPacked.eff : v;

    const totalOut = spec.queryLen * spec.numHeads * spec.headDim;
    const extraElems = overDispatch * spec.headDim;
    const qBuf = makeBuf(qPacked ? qPacked.u16 : q, owned);
    const kBuf = makeBuf(kPacked ? kPacked.u16 : k, owned);
    const vBuf = makeBuf(vPacked ? vPacked.u16 : v, owned);
    const outBuf = makePoisonedOut(totalOut, isF16Out, owned, extraElems);
    const kvLenBuf = makeBuf(new Uint32Array([kvLenBufVal]), owned);
    const pageBuf = makeBuf(pageTable, owned);

    await unifiedKernelWrapper(
      'attention',
      device,
      variant,
      [qBuf, kBuf, vBuf, outBuf, kvLenBuf, pageBuf],
      {
        num_heads: spec.numHeads,
        num_kv_heads: spec.numKVHeads,
        head_dim: spec.headDim,
        seq_len: spec.uniformSeqLen ?? spec.effectiveSeqLen,
        query_len: spec.queryLen,
        scale: spec.scale,
        is_causal: spec.isCausal ? 1 : 0,
        start_pos: spec.startPos,
        attn_softcap: spec.attnSoftcap,
        sliding_window: spec.slidingWindow,
        kv_len_source: spec.kvLenSource,
        kv_start: spec.kvStart,
        page_size: spec.pageSize,
        kv_layout: spec.kvLayout,
        bidirectional_span_start: spec.bidirStart,
        bidirectional_span_length: spec.bidirLen,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
      },
      [spec.queryLen * spec.numHeads + overDispatch, 1, 1],
      { WORKGROUP_SIZE: wg }
    );

    const ref = attentionCpuF64(qEff, kEff, vEff, spec, pageTable);
    let maxAbs = 0;
    if (isF16Out) {
      const readCount = totalOut + extraElems + CANARY_COUNT;
      const gotU16 = new Uint16Array(await readBuffer(outBuf, Math.ceil(readCount / 2) * 4));
      for (let i = totalOut; i < readCount; i++) {
        assert.equal(gotU16[i], CANARY_U16, `${label} f16 canary corrupted at ${i}`);
      }
      for (let i = 0; i < totalOut; i++) {
        const g = float16ToFloat32(gotU16[i]);
        const w = float16ToFloat32(float32ToFloat16(ref[i]));
        assert.ok(Number.isFinite(g), `${label}[${i}] non-finite f16`);
        if (exactZero) assert.equal(g, 0, `${label}[${i}] expected exact 0, got ${g}`);
        const err = Math.abs(g - w);
        assert.ok(err <= absTol + relTol * Math.abs(w), `${label}[${i}] got=${g} want=${w} err=${err}`);
        if (err > maxAbs) maxAbs = err;
      }
    } else {
      const readCount = totalOut + extraElems + CANARY_COUNT;
      const got = new Float32Array(await readBuffer(outBuf, readCount * 4));
      for (let i = totalOut; i < readCount; i++) {
        assert.equal(got[i], CANARY_F32, `${label} f32 canary corrupted at ${i}: ${got[i]}`);
      }
      for (let i = 0; i < totalOut; i++) {
        const g = got[i];
        const w = ref[i];
        assert.ok(Number.isFinite(g), `${label}[${i}] non-finite: ${g}`);
        if (exactZero) assert.equal(g, 0, `${label}[${i}] expected exact 0, got ${g}`);
        const err = Math.abs(g - w);
        assert.ok(err <= absTol + relTol * Math.abs(w), `${label}[${i}] got=${g} want=${w} err=${err}`);
        if (err > maxAbs) maxAbs = err;
      }
    }
    return maxAbs;
  } finally {
    owned.forEach((buf) => buf.destroy());
  }
}

const baseVariants = caps.hasF16
  ? ['prefill_streaming', 'prefill_streaming_f16', 'prefill_streaming_f16kv']
  : ['prefill_streaming'];
const decodeVariants = caps.hasF16
  ? ['decode_streaming', 'decode_streaming_f16', 'decode_streaming_f16kv']
  : ['decode_streaming'];
const summary = { headDims: {}, layouts: {}, risingProbes: {}, constantVProbes: {}, edgeCases: {} };

try {
  // 1. All 10 head_dim boundaries across all 3 variants + WG=64 and WG=32 overrides + overdispatch canaries.
  for (const variant of baseVariants) {
    summary.headDims[variant] = 0;
    const isF16Out = variant.endsWith('_f16');
    const absTol = isF16Out ? 2e-3 : 1e-5;
    const relTol = isF16Out ? 2e-3 : 1e-4;
    for (const [headDim, wg, queryLen, seqLen] of [
      [1, 64, 3, 11],
      [63, 64, 3, 13],
      [64, 32, 2, 17],
      [65, 64, 3, 15],
      [127, 64, 2, 19],
      [128, 32, 2, 21],
      [129, 64, 2, 17],
      [256, 64, 2, 23],
      [511, 64, 2, 13],
      [512, 32, 1, 17],
      [512, 64, 2, 19],
    ]) {
      const numHeads = 6, numKVHeads = 2;
      const { q, k, v } = makeDistinctQKV(queryLen, seqLen, numHeads, numKVHeads, headDim, headDim);
      const spec = {
        numHeads, numKVHeads, headDim, effectiveSeqLen: seqLen, queryLen,
        scale: 1 / Math.sqrt(headDim), isCausal: true, startPos: seqLen - queryLen,
        attnSoftcap: 0, slidingWindow: 0, kvLenSource: 0, kvStart: 0, pageSize: 1, kvLayout: 0,
        bidirStart: 0, bidirLen: 0,
      };
      const err = await runStreamingCase({
        variant, q, k, v, spec, wg, overDispatch: 2, absTol, relTol,
        label: `${variant}(D=${headDim},wg=${wg})`,
      });
      summary.headDims[variant] = Math.max(summary.headDims[variant], err);
    }
  }

  // 2. Decode variants + layouts, masking, bidirectional span, sliding window (contiguous + ring),
  // non-identity paged KV crossing boundaries, buffer-sourced kv_len (0 vs nonzero), softcap, all-masked.
  for (const variant of decodeVariants) {
    summary.layouts[variant] = 0;
    const isF16Out = variant.endsWith('_f16');
    const absTol = isF16Out ? 2e-3 : 1e-5;
    const relTol = isF16Out ? 2e-3 : 1e-4;
    const numHeads = 4, numKVHeads = 2, headDim = 65;

    // 2a. Non-causal + independent startPos/kvStart + small softcap (2.0) + large softcap (50.0)
    for (const softcap of [0, 2.0, 50.0]) {
      const physLen = 28;
      const { q, k, v } = makeDistinctQKV(3, physLen, numHeads, numKVHeads, headDim, 7 + softcap);
      const spec = {
        numHeads, numKVHeads, headDim, effectiveSeqLen: 15, queryLen: 3,
        scale: 1 / Math.sqrt(headDim), isCausal: false, startPos: 9,
        attnSoftcap: softcap, slidingWindow: 0, kvLenSource: 0, kvStart: 5, pageSize: 1, kvLayout: 0,
        bidirStart: 0, bidirLen: 0,
      };
      summary.layouts[variant] = Math.max(summary.layouts[variant], await runStreamingCase({
        variant, q, k, v, spec, absTol, relTol, label: `${variant}(softcap=${softcap})`,
      }));
    }

    // 2b. Causal + bidirectional span checking both endpoints (start=6, len=5 => [6..10])
    {
      const physLen = 20;
      const { q, k, v } = makeDistinctQKV(6, physLen, numHeads, numKVHeads, headDim, 19);
      const spec = {
        numHeads, numKVHeads, headDim, effectiveSeqLen: 15, queryLen: 6,
        scale: 1 / Math.sqrt(headDim), isCausal: true, startPos: 5,
        attnSoftcap: 0, slidingWindow: 0, kvLenSource: 0, kvStart: 2, pageSize: 1, kvLayout: 0,
        bidirStart: 6, bidirLen: 5,
      };
      summary.layouts[variant] = Math.max(summary.layouts[variant], await runStreamingCase({
        variant, q, k, v, spec, absTol, relTol, label: `${variant}(bidir-span)`,
      }));
    }

    // 2c. Sliding window contiguous (kv_layout=0) + ring wraparound (kv_layout=1)
    for (const kvLayout of [0, 1]) {
      const slidingWindow = 7;
      const physLen = kvLayout === 1 ? slidingWindow : 30;
      const { q, k, v } = makeDistinctQKV(4, physLen, numHeads, numKVHeads, headDim, 31 + kvLayout);
      const spec = {
        numHeads, numKVHeads, headDim, effectiveSeqLen: 13, queryLen: 4,
        scale: 1 / Math.sqrt(headDim), isCausal: true, startPos: 12,
        attnSoftcap: 0, slidingWindow, kvLenSource: 0, kvStart: 6, pageSize: 1, kvLayout,
        bidirStart: 0, bidirLen: 0,
      };
      summary.layouts[variant] = Math.max(summary.layouts[variant], await runStreamingCase({
        variant, q, k, v, spec, absTol, relTol, label: `${variant}(window-layout=${kvLayout})`,
      }));
    }

    // 2d. Paged KV (kv_layout=2) with non-identity page map crossing page boundaries + poisoned masked pages
    {
      const pageSize = 4, numPages = 4;
      const { q, k, v } = makeDistinctQKV(3, numPages * pageSize, numHeads, numKVHeads, headDim, 43);
      // Pages 0..3 hold valid data at non-identity physical pages; page 4 is poisoned to catch masked page reads.
      const pageTable = new Uint32Array([3, 0, 2, 1, 0x7fffffff, 0x7fffffff]);
      const spec = {
        numHeads, numKVHeads, headDim, effectiveSeqLen: 14, queryLen: 3,
        scale: 1 / Math.sqrt(headDim), isCausal: true, startPos: 11,
        attnSoftcap: 0, slidingWindow: 0, kvLenSource: 0, kvStart: 2, pageSize, kvLayout: 2,
        bidirStart: 0, bidirLen: 0,
      };
      summary.layouts[variant] = Math.max(summary.layouts[variant], await runStreamingCase({
        variant, q, k, v, spec, pageTable, absTol, relTol, label: `${variant}(paged)`,
      }));
    }

    // 2e. Buffer-sourced kv_len_source=1: buffer=0 with uniform=16 -> exact 0; buffer=13 with uniform=0 -> matches
    {
      const { q, k, v } = makeDistinctQKV(2, 16, numHeads, numKVHeads, headDim, 59);
      const specZero = {
        numHeads, numKVHeads, headDim, effectiveSeqLen: 0, uniformSeqLen: 16, queryLen: 2,
        scale: 1 / Math.sqrt(headDim), isCausal: true, startPos: 5,
        attnSoftcap: 0, slidingWindow: 0, kvLenSource: 1, kvStart: 0, pageSize: 1, kvLayout: 0,
        bidirStart: 0, bidirLen: 0,
      };
      await runStreamingCase({
        variant, q, k, v, spec: specZero, kvLenBufVal: 0, absTol: 0, relTol: 0, exactZero: true,
        label: `${variant}(kvLenBuf=0)`,
      });

      const specNonZero = { ...specZero, effectiveSeqLen: 13, uniformSeqLen: 0, startPos: 12 };
      summary.layouts[variant] = Math.max(summary.layouts[variant], await runStreamingCase({
        variant, q, k, v, spec: specNonZero, kvLenBufVal: 13, absTol, relTol,
        label: `${variant}(kvLenBuf=13)`,
      }));
    }

    // 2f. All-masked KV (startPos=0, kvStart=5, causal=1) -> exact 0 without reading masked K/V or invalid page
    {
      const { q, k, v } = makeDistinctQKV(1, 4, numHeads, numKVHeads, headDim, 71);
      const specAllMasked = {
        numHeads, numKVHeads, headDim, effectiveSeqLen: 8, queryLen: 1,
        scale: 1 / Math.sqrt(headDim), isCausal: true, startPos: 0,
        attnSoftcap: 0, slidingWindow: 0, kvLenSource: 0, kvStart: 5, pageSize: 4, kvLayout: 2,
        bidirStart: 0, bidirLen: 0,
      };
      await runStreamingCase({
        variant, q, k, v, spec: specAllMasked, pageTable: new Uint32Array([0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff]),
        absTol: 0, relTol: 0, exactZero: true, label: `${variant}(all-masked-paged)`,
      });
    }
  }

  // 3. Rising-score + signed-V cancellation probes (both increasing and reversed K+V order)
  for (const [seqLen, split, testF16] of [
    [2048, 1151, true],
    [4096, 2540, false],
    [8192, 5873, false],
  ]) {
    const headDim = 64;
    const q = new Float32Array(headDim);
    q[0] = 8.0;
    for (const reversed of [false, true]) {
      const k = new Float32Array(seqLen * headDim);
      const v = new Float32Array(seqLen * headDim);
      for (let idx = 0; idx < seqLen; idx++) {
        const logicalK = reversed ? (seqLen - 1 - idx) : idx;
        k[idx * headDim] = Math.fround(logicalK / 4096);
        const vVal = logicalK < split ? 1.0 : -1.0;
        v.fill(vVal, idx * headDim, (idx + 1) * headDim);
      }
      const spec = {
        numHeads: 1, numKVHeads: 1, headDim, effectiveSeqLen: seqLen, queryLen: 1,
        scale: 0.125, isCausal: false, startPos: 0, attnSoftcap: 0, slidingWindow: 0,
        kvLenSource: 0, kvStart: 0, pageSize: 1, kvLayout: 0, bidirStart: 0, bidirLen: 0,
      };
      const tag = `${seqLen}_${reversed ? 'rev' : 'inc'}`;
      summary.risingProbes[`f32_${tag}`] = await runStreamingCase({
        variant: 'prefill_streaming', q, k, v, spec, absTol: 1e-5, relTol: 1e-4,
        label: `rising-f32(${tag})`,
      });
      if (testF16 && caps.hasF16) {
        summary.risingProbes[`f16kv_${tag}`] = await runStreamingCase({
          variant: 'prefill_streaming_f16kv', q, k, v, spec, absTol: 1e-5, relTol: 1e-4,
          label: `rising-f16kv(${tag})`,
        });
        summary.risingProbes[`f16_${tag}`] = await runStreamingCase({
          variant: 'prefill_streaming_f16', q, k, v, spec, absTol: 1e-4, relTol: 1e-3,
          label: `rising-f16(${tag})`,
        });
      }
    }
  }

  // 4. Online-softmax edge cases: large late max, alternating +/- V, all scores equal.
  for (const mode of ['late-max', 'alt-sign-v', 'equal-scores']) {
    const seqLen = 257, headDim = 64;
    const q = new Float32Array(headDim);
    q[0] = 1.0;
    const k = new Float32Array(seqLen * headDim);
    const v = new Float32Array(seqLen * headDim);
    for (let i = 0; i < seqLen; i++) {
      if (mode === 'late-max') k[i * headDim] = i === seqLen - 1 ? 60.0 : -15.0;
      else if (mode === 'alt-sign-v') k[i * headDim] = Math.sin(i * 0.11) * 4.0;
      else k[i * headDim] = -12.0;
      v.fill(mode === 'alt-sign-v' ? (i % 2 === 0 ? 1.0 : -1.0) : Math.sin(i * 0.23 + 0.5), i * headDim, (i + 1) * headDim);
    }
    const spec = {
      numHeads: 1, numKVHeads: 1, headDim, effectiveSeqLen: seqLen, queryLen: 1,
      scale: 1.0, isCausal: false, startPos: 0, attnSoftcap: 0, slidingWindow: 0,
      kvLenSource: 0, kvStart: 0, pageSize: 1, kvLayout: 0, bidirStart: 0, bidirLen: 0,
    };
    summary.edgeCases[mode] = await runStreamingCase({
      variant: 'prefill_streaming', q, k, v, spec, absTol: 1e-5, relTol: 1e-4,
      label: `edge(${mode})`,
    });
  }

  // 5. Constant-V invariant & tail-mass preservation at seq_len=4096 (f32 and f16kv):
  // K[peak]=0, K[other]=-16.75 (and -18.5), testing both V=1 constant and V=[1 at peak, 0 elsewhere]
  // in both forward and reversed peak positions.
  {
    const seqLen = 4096, headDim = 64;
    const q = new Float32Array(headDim);
    q[0] = 8.0;
    const spec = {
      numHeads: 1, numKVHeads: 1, headDim, effectiveSeqLen: seqLen, queryLen: 1,
      scale: 0.125, isCausal: false, startPos: 0, attnSoftcap: 0, slidingWindow: 0,
      kvLenSource: 0, kvStart: 0, pageSize: 1, kvLayout: 0, bidirStart: 0, bidirLen: 0,
    };
    const kvVariants = caps.hasF16 ? ['prefill_streaming', 'prefill_streaming_f16kv'] : ['prefill_streaming'];
    for (const variant of kvVariants) {
      for (const [name, tailVal, reversed, firstOnly] of [
        ['constV_inc_1675', -16.75, false, false],
        ['constV_rev_1675', -16.75, true, false],
        ['peakOnlyV_inc_1675', -16.75, false, true],
        ['peakOnlyV_rev_1675', -16.75, true, true],
        ['peakOnlyV_inc_1850', -18.5, false, true],
      ]) {
        const k = new Float32Array(seqLen * headDim);
        const v = new Float32Array(seqLen * headDim);
        const peakIdx = reversed ? seqLen - 1 : 0;
        for (let i = 0; i < seqLen; i++) {
          k[i * headDim] = i === peakIdx ? 0.0 : Math.fround(tailVal);
          v.fill(firstOnly ? (i === peakIdx ? 1.0 : 0.0) : 1.0, i * headDim, (i + 1) * headDim);
        }
        summary.constantVProbes[`${variant}_${name}`] = await runStreamingCase({
          variant, q, k, v, spec, absTol: 1e-5, relTol: 1e-4,
          label: `${variant}(${name})`,
        });
      }
    }
  }

  assert.deepEqual(gpuErrors, [], `WebGPU validation errors: ${gpuErrors.join('; ')}`);
  console.log(JSON.stringify({ test: 'attention-streaming-parity-gpu', passed: true, summary }));
} finally {
  destroyDevice();
  releaseNodeWebGPU();
}
