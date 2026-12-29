import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { readBuffer } from '../../src/memory/buffer-pool.js';
import { validateAttentionVariant } from '../../src/gpu/kernels/attention/plan.js';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';

// Contract check: explicit shared-memory budgets for tiled_large prefill and paged decode variants.
{
  const caps = { hasF16: true, hasSubgroups: true, adapterInfo: null };
  assert.throws(
    () => validateAttentionVariant('decode_paged_f16', true, true, true, caps, 64, 512, 10271),
    /requires shared >= 10272/
  );
  assert.equal(validateAttentionVariant('decode_paged_f16', true, true, true, caps, 64, 512, 10272), 'decode_paged_f16');

  assert.throws(
    () => validateAttentionVariant('decode_paged_f16kv', true, true, false, caps, 64, 512, 10271),
    /requires shared >= 10272/
  );
  assert.equal(validateAttentionVariant('decode_paged_f16kv', true, true, false, caps, 64, 512, 10272), 'decode_paged_f16kv');

  assert.throws(
    () => validateAttentionVariant('prefill', false, false, false, caps, 64, 512, 6159),
    /requires shared >= 6160/
  );
  assert.equal(validateAttentionVariant('prefill', false, false, false, caps, 64, 512, 6160), 'prefill');

  assert.throws(
    () => validateAttentionVariant('prefill_f16', false, true, true, caps, 64, 512, 5135),
    /requires shared >= 5136/
  );
  assert.equal(validateAttentionVariant('prefill_f16', false, true, true, caps, 64, 512, 5136), 'prefill_f16');

  assert.throws(
    () => validateAttentionVariant('prefill_f16kv', false, true, false, caps, 64, 512, 5135),
    /requires shared >= 5136/
  );
  assert.equal(validateAttentionVariant('prefill_f16kv', false, true, false, caps, 64, 512, 5136), 'prefill_f16kv');
}

const requireGpu = process.argv.includes('--require-gpu');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`attention-prefill-large-2d-gpu: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
const caps = getKernelCapabilities();
if (!caps?.hasF16) {
  assert(!requireGpu, 'shader-f16 is required for attention_f16kv and attention_f16');
  console.log('attention-prefill-large-2d-gpu: skipped (no shader-f16)');
  destroyDevice();
  releaseNodeWebGPU();
  process.exit(0);
}

const gpuErrors = [];
device.addEventListener('uncapturederror', (event) => gpuErrors.push(event.error.message));

const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
const CANARY_F32 = 9001.25;
const CANARY_F16 = float32ToFloat16(300.5);
const CANARY_COUNT = 16;

function makeBuf(data, owned, usage = STORAGE) {
  const byteLen = Math.max(16, Math.ceil(data.byteLength / 4) * 4);
  const buf = device.createBuffer({ size: byteLen, usage });
  const padded = new Uint8Array(byteLen);
  padded.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  device.queue.writeBuffer(buf, 0, padded);
  owned.push(buf);
  return buf;
}

function makeUniform(cfg, owned) {
  const buf = new ArrayBuffer(80);
  const dv = new DataView(buf);
  dv.setUint32(0, cfg.numHeads, true);
  dv.setUint32(4, cfg.numKvHeads, true);
  dv.setUint32(8, cfg.headDim, true);
  dv.setUint32(12, cfg.kvLenSource ? 0 : cfg.seqLen, true);
  dv.setUint32(16, cfg.queryLen, true);
  dv.setFloat32(20, cfg.scale, true);
  dv.setUint32(24, cfg.isCausal ? 1 : 0, true);
  dv.setUint32(28, cfg.startPos >>> 0, true);
  dv.setFloat32(32, cfg.attnSoftcap ?? 0, true);
  dv.setUint32(36, cfg.slidingWindow ?? 0, true);
  dv.setUint32(40, cfg.kvLenSource ? 1 : 0, true);
  dv.setUint32(44, cfg.kvStart >>> 0, true);
  dv.setUint32(48, cfg.pageSize ?? 0, true);
  dv.setUint32(52, cfg.kvLayout ?? 0, true);
  dv.setUint32(56, (cfg.biStart ?? 0) >>> 0, true);
  dv.setUint32(60, (cfg.biLen ?? 0) >>> 0, true);
  return makeBuf(new Uint8Array(buf), owned, UNIFORM);
}

function packF16(f32) {
  const u16 = new Uint16Array(Math.ceil(f32.length / 2) * 2);
  const eff = new Float32Array(f32.length);
  for (let i = 0; i < f32.length; i++) {
    u16[i] = float32ToFloat16(f32[i]);
    eff[i] = float16ToFloat32(u16[i]);
  }
  return { u16, eff };
}

function makePoisonedOut(count, isF16, owned) {
  if (isF16) {
    const arr = new Uint16Array(Math.ceil((count + CANARY_COUNT) / 2) * 2);
    arr.fill(0x7e00, 0, count);
    arr.fill(CANARY_F16, count, count + CANARY_COUNT);
    return makeBuf(arr, owned);
  }
  const arr = new Float32Array(count + CANARY_COUNT);
  arr.fill(Number.NaN, 0, count);
  arr.fill(CANARY_F32, count);
  return makeBuf(arr, owned);
}

function isBidirectionalVisible(absQ, absK, biStart, biLen) {
  if (biLen === 0) return false;
  return absQ >= biStart && (absQ - biStart) < biLen && absK >= biStart && (absK - biStart) < biLen;
}

function attentionCpuF64(q, k, v, cfg, pageTable) {
  const {
    numHeads, numKvHeads, headDim, seqLen, queryLen, scale, isCausal,
    startPos, attnSoftcap = 0, slidingWindow = 0, kvStart = 0,
    pageSize = 0, kvLayout = 0, biStart = 0, biLen = 0,
  } = cfg;
  const headsPerKv = numHeads / numKvHeads;
  const out = new Float64Array(queryLen * numHeads * headDim);
  const getKvPos = (kp) => {
    const absKey = (kvStart + kp) >>> 0;
    if (kvLayout === 1 && slidingWindow > 0) return absKey % slidingWindow;
    if (kvLayout === 2) {
      const pageIdx = Math.floor(absKey / pageSize);
      return pageTable[pageIdx] * pageSize + (absKey - pageIdx * pageSize);
    }
    return absKey;
  };
  for (let qp = 0; qp < queryLen; qp++) {
    const absQ = (qp + startPos) >>> 0;
    for (let h = 0; h < numHeads; h++) {
      const kvh = Math.floor(h / headsPerKv);
      const qOff = (qp * numHeads + h) * headDim;
      const scores = [];
      const active = [];
      let maxS = -Infinity;
      for (let kp = 0; kp < seqLen; kp++) {
        const absK = (kvStart + kp) >>> 0;
        let masked = false;
        if (isCausal && absK > absQ) {
          masked = !isBidirectionalVisible(absQ, absK, biStart, biLen);
        }
        if (!masked && slidingWindow > 0 && absQ >= slidingWindow) {
          if (absK < ((absQ - slidingWindow + 1) >>> 0)) masked = true;
        }
        if (masked) continue;
        const kRow = getKvPos(kp);
        const kOff = (kRow * numKvHeads + kvh) * headDim;
        let dot = 0;
        for (let d = 0; d < headDim; d++) dot += q[qOff + d] * k[kOff + d];
        let s = dot * scale;
        if (attnSoftcap > 0) s = Math.tanh(s / attnSoftcap) * attnSoftcap;
        scores.push(s);
        active.push(kRow);
        if (s > maxS) maxS = s;
      }
      if (active.length === 0) continue;
      let l = 0;
      const acc = new Float64Array(headDim);
      for (let i = 0; i < active.length; i++) {
        const p = Math.exp(scores[i] - maxS);
        l += p;
        const vOff = (active[i] * numKvHeads + kvh) * headDim;
        for (let d = 0; d < headDim; d++) acc[d] += p * v[vOff + d];
      }
      const oOff = (qp * numHeads + h) * headDim;
      for (let d = 0; d < headDim; d++) out[oOff + d] = l > 0 ? acc[d] / l : 0;
    }
  }
  return out;
}

const CASES = [
  { name: 'hd1_causal', numHeads: 2, numKvHeads: 1, headDim: 1, queryLen: 5, seqLen: 7, isCausal: true, startPos: 2, kvStart: 0 },
  { name: 'hd3_noncausal', numHeads: 4, numKvHeads: 2, headDim: 3, queryLen: 9, seqLen: 11, isCausal: false, startPos: 0, kvStart: 0 },
  { name: 'hd15_softcap_gqa', numHeads: 4, numKvHeads: 1, headDim: 15, queryLen: 19, seqLen: 23, isCausal: true, startPos: 4, kvStart: 0, attnSoftcap: 30.0 },
  { name: 'hd32_sliding_window', numHeads: 2, numKvHeads: 2, headDim: 32, queryLen: 35, seqLen: 40, isCausal: true, startPos: 5, kvStart: 0, slidingWindow: 12 },
  { name: 'hd48_ring_kv_len_buf', numHeads: 4, numKvHeads: 2, headDim: 48, queryLen: 17, seqLen: 20, isCausal: true, startPos: 25, kvStart: 10, slidingWindow: 24, kvLayout: 1, kvLenSource: true },
  { name: 'hd63_paged_kv', numHeads: 4, numKvHeads: 2, headDim: 63, queryLen: 33, seqLen: 37, isCausal: true, startPos: 12, kvStart: 8, pageSize: 8, kvLayout: 2 },
  { name: 'hd64_bidir_cross_kv_block', numHeads: 2, numKvHeads: 1, headDim: 64, queryLen: 16, seqLen: 20, isCausal: true, startPos: 0, kvStart: 0, biStart: 4, biLen: 9 },
  { name: 'hd64_seq0_zero_out', numHeads: 2, numKvHeads: 1, headDim: 64, queryLen: 17, seqLen: 0, isCausal: true, startPos: 0, kvStart: 0 },
  { name: 'hd64_all_masked_zero_out', numHeads: 2, numKvHeads: 1, headDim: 64, queryLen: 5, seqLen: 10, isCausal: true, startPos: 0, kvStart: 20 },
  { name: 'hd16_wrap_span_visible', numHeads: 2, numKvHeads: 1, headDim: 16, queryLen: 1, seqLen: 2, isCausal: true, startPos: 0xfffffffe, kvStart: 0xfffffffe, slidingWindow: 2, kvLayout: 1, biStart: 0xfffffffe, biLen: 2, customWrapTest: true, expectConstant: 2.0 },
  { name: 'hd16_wrap_no_span', numHeads: 2, numKvHeads: 1, headDim: 16, queryLen: 1, seqLen: 2, isCausal: true, startPos: 0xfffffffe, kvStart: 0xfffffffe, slidingWindow: 2, kvLayout: 1, biStart: 0, biLen: 0, customWrapTest: true, expectConstant: 1.0 },
];

const TARGETS = [
  { id: 'prefill', file: 'attention.wgsl', qF16: false, kvF16: false, outF16: false },
  { id: 'prefill_f16kv', file: 'attention_f16kv.wgsl', qF16: false, kvF16: true, outF16: false },
  { id: 'prefill_f16', file: 'attention_f16.wgsl', qF16: true, kvF16: true, outF16: true },
];

const summary = {};

try {
  for (const tgt of TARGETS) {
    const code = await fs.readFile(new URL(`../../src/gpu/kernels/${tgt.file}`, import.meta.url), 'utf8');
    const mod = device.createShaderModule({ code });
    const pipe = device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } });

    let worstErr = 0;
    for (let ci = 0; ci < CASES.length; ci++) {
      const c = { ...CASES[ci], scale: Math.fround(1 / Math.sqrt(CASES[ci].headDim)) };
      const owned = [];
      try {
        let kvRows;
        let pageTable = new Uint32Array([0, 1, 2, 3]);
        if (c.kvLayout === 1 && c.slidingWindow > 0) {
          kvRows = c.slidingWindow;
        } else if (c.kvLayout === 2) {
          const numPages = Math.max(1, Math.ceil((c.kvStart + Math.max(1, c.seqLen)) / c.pageSize));
          pageTable = Uint32Array.from({ length: numPages }, (_, i) => numPages - 1 - i);
          kvRows = numPages * c.pageSize;
        } else {
          kvRows = Math.max(1, c.kvStart + c.seqLen);
        }

        const qLen = c.queryLen * c.numHeads * c.headDim;
        const kvLenElems = kvRows * c.numKvHeads * c.headDim;
        let qRaw;
        let kRaw;
        let vRaw;
        if (c.customWrapTest) {
          qRaw = new Float32Array(qLen);
          kRaw = new Float32Array(kvLenElems);
          vRaw = new Float32Array(kvLenElems);
          const rowStride = c.numKvHeads * c.headDim;
          vRaw.fill(1.0, 0, rowStride);
          vRaw.fill(3.0, rowStride, rowStride * 2);
        } else {
          qRaw = Float32Array.from({ length: qLen }, (_, i) => Math.fround(Math.sin((i + 1) * 0.19 + ci) * 0.7));
          kRaw = Float32Array.from({ length: kvLenElems }, (_, i) => Math.fround(Math.cos((i + 1) * 0.13 - ci) * 0.7));
          vRaw = Float32Array.from({ length: kvLenElems }, (_, i) => Math.fround(Math.sin((i + 1) * 0.11 + ci * 2) * 0.8));
        }

        const qPacked = tgt.qF16 ? packF16(qRaw) : { u16: null, eff: qRaw };
        const kPacked = tgt.kvF16 ? packF16(kRaw) : { u16: null, eff: kRaw };
        const vPacked = tgt.kvF16 ? packF16(vRaw) : { u16: null, eff: vRaw };

        const uBuf = makeUniform(c, owned);
        const qBuf = makeBuf(tgt.qF16 ? qPacked.u16 : qRaw, owned);
        const kBuf = makeBuf(tgt.kvF16 ? kPacked.u16 : kRaw, owned);
        const vBuf = makeBuf(tgt.kvF16 ? vPacked.u16 : vRaw, owned);
        const outBuf = makePoisonedOut(qLen, tgt.outF16, owned);
        const kvLenBuf = makeBuf(new Uint32Array([c.seqLen]), owned);
        const pageBuf = makeBuf(pageTable, owned);

        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [uBuf, qBuf, kBuf, vBuf, outBuf, kvLenBuf, pageBuf].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        const wgX = (Math.ceil(c.queryLen / 32) + 1) * c.numHeads;
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wgX, 1, 1);
        pass.end();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();

        const readBytes = Math.ceil(((qLen + CANARY_COUNT) * (tgt.outF16 ? 2 : 4)) / 4) * 4;
        const raw = await readBuffer(outBuf, readBytes);
        const got = tgt.outF16
          ? Float32Array.from(new Uint16Array(raw, 0, qLen), float16ToFloat32)
          : new Float32Array(raw, 0, qLen);

        if (tgt.outF16) {
          const tail = new Uint16Array(raw, 0, qLen + CANARY_COUNT);
          for (let i = 0; i < CANARY_COUNT; i++) {
            assert.equal(tail[qLen + i], CANARY_F16, `${tgt.id} ${c.name} f16 canary ${i} corrupted`);
          }
        } else {
          const tail = new Float32Array(raw, qLen * 4, CANARY_COUNT);
          for (let i = 0; i < CANARY_COUNT; i++) {
            assert.equal(tail[i], CANARY_F32, `${tgt.id} ${c.name} f32 canary ${i} corrupted`);
          }
        }

        if (c.expectConstant !== undefined) {
          for (let i = 0; i < qLen; i++) {
            assert.equal(got[i], c.expectConstant, `${tgt.id} ${c.name}[${i}] got=${got[i]} want=${c.expectConstant}`);
          }
        } else {
          const ref = attentionCpuF64(qPacked.eff, kPacked.eff, vPacked.eff, c, pageTable);
          const tol = tgt.outF16 ? 2e-3 : 2e-4;
          for (let i = 0; i < qLen; i++) {
            assert.ok(Number.isFinite(got[i]), `${tgt.id} ${c.name}[${i}] non-finite`);
            const err = Math.abs(got[i] - ref[i]);
            assert.ok(err <= tol + tol * Math.abs(ref[i]), `${tgt.id} ${c.name}[${i}] got=${got[i]} want=${ref[i]} err=${err}`);
            if (err > worstErr) worstErr = err;
          }
        }
      } finally {
        owned.forEach((b) => b.destroy());
      }
    }
    summary[tgt.id] = { cases: CASES.length, worstErr: Number(worstErr.toExponential(3)) };
  }

  assert.deepEqual(gpuErrors, [], `WebGPU validation errors: ${gpuErrors.join('; ')}`);
  console.log(JSON.stringify({ test: 'attention-prefill-large-2d-gpu', passed: true, contractChecks: 10, summary }));
} finally {
  destroyDevice();
  releaseNodeWebGPU();
}
