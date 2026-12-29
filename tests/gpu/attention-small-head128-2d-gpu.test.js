import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { KERNEL_CONFIGS } from '../../src/gpu/kernels/kernel-configs.js';
import { readBuffer } from '../../src/memory/buffer-pool.js';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';

const requireGpu = process.argv.includes('--require-gpu');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`attention-small-head128-2d-gpu: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
const caps = getKernelCapabilities();
if (!caps?.hasF16) {
  assert(!requireGpu, 'shader-f16 is required for f16kv/f16 attention variants');
  console.log('attention-small-head128-2d-gpu: skipped (no shader-f16)');
  destroyDevice();
  releaseNodeWebGPU();
  process.exit(0);
}

const gpuErrors = [];
device.addEventListener('uncapturederror', (event) => gpuErrors.push(event.error.message));

const STORAGE_USAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const UNIFORM_USAGE = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
const CANARY_F32 = 9001.25;
const CANARY_F16 = float32ToFloat16(300.5);
const CANARY_COUNT = 16;

function makeBuf(data, owned, usage = STORAGE_USAGE) {
  const byteLen = Math.max(16, Math.ceil(data.byteLength / 4) * 4);
  const buf = device.createBuffer({ size: byteLen, usage });
  const padded = new Uint8Array(byteLen);
  padded.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  device.queue.writeBuffer(buf, 0, padded);
  owned.push(buf);
  return buf;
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

function packF16(values) {
  const u16 = new Uint16Array(Math.ceil(values.length / 2) * 2);
  const eff = new Float32Array(values.length);
  for (let i = 0; i < values.length; i++) {
    u16[i] = float32ToFloat16(values[i]);
    eff[i] = float16ToFloat32(u16[i]);
  }
  return { u16, eff };
}

function attentionCpuF64({
  q, k, v, numHeads, numKvHeads, headDim, queryLen, seqLen, scale,
  isCausal, startPos, softcap, slidingWindow, kvStart, twoSided,
}) {
  const out = new Float64Array(queryLen * numHeads * headDim);
  const headsPerKv = numHeads / numKvHeads;
  const scores = new Float64Array(seqLen);
  for (let qp = 0; qp < queryLen; qp++) {
    const absQ = qp + startPos;
    let minK = 0;
    let maxK = seqLen;
    if (isCausal) {
      if (absQ < kvStart) maxK = 0;
      else maxK = Math.min(seqLen, absQ - kvStart + 1);
    } else if (twoSided && slidingWindow > 0) {
      const rightExcl = absQ + slidingWindow;
      if (rightExcl <= kvStart) maxK = 0;
      else maxK = Math.min(seqLen, rightExcl - kvStart);
    }
    if (slidingWindow > 0 && absQ >= slidingWindow) {
      const minAbs = absQ - slidingWindow + 1;
      if (minAbs > kvStart) minK = Math.min(seqLen, minAbs - kvStart);
    }
    for (let h = 0; h < numHeads; h++) {
      const kvh = Math.floor(h / headsPerKv);
      const qBase = (qp * numHeads + h) * headDim;
      const oBase = qBase;
      if (minK >= maxK) continue;
      let maxS = -Infinity;
      let hasNonFiniteScore = false;
      for (let kp = minK; kp < maxK; kp++) {
        const kBase = (kp * numKvHeads + kvh) * headDim;
        let dot = 0;
        for (let d = 0; d < headDim; d++) dot += q[qBase + d] * k[kBase + d];
        let s = dot * scale;
        if (softcap > 0) s = Math.tanh(s / softcap) * softcap;
        scores[kp] = s;
        if (!Number.isFinite(s)) hasNonFiniteScore = true;
        else if (s > maxS) maxS = s;
      }
      if (hasNonFiniteScore) {
        for (let d = 0; d < headDim; d++) out[oBase + d] = Number.NaN;
        continue;
      }
      let sum = 0;
      for (let kp = minK; kp < maxK; kp++) {
        const w = Math.exp(scores[kp] - maxS);
        sum += w;
        const vBase = (kp * numKvHeads + kvh) * headDim;
        for (let d = 0; d < headDim; d++) out[oBase + d] += w * v[vBase + d];
      }
      if (sum > 0) {
        for (let d = 0; d < headDim; d++) out[oBase + d] /= sum;
      }
    }
  }
  return out;
}

// Verify registry metadata on all 9 aliases (prefill + decode + head128).
const ALIAS_EXPECTATIONS = [
  ['prefill_small', [4, 32, 1], 32, 12304],
  ['decode_small', [4, 32, 1], 32, 12304],
  ['prefill_small_two_sided', [4, 32, 1], 32, 12304],
  ['decode_small_two_sided', [4, 32, 1], 32, 12304],
  ['prefill_small_f16', [4, 32, 1], 32, 8208],
  ['decode_small_f16', [4, 32, 1], 32, 8208],
  ['prefill_small_f16kv', [4, 32, 1], 32, 8208],
  ['decode_small_f16kv', [4, 32, 1], 32, 8208],
  ['prefill_head128_f16kv', [4, 32, 1], 32, 6160],
];
for (const [name, wg, qBlock, reqShared] of ALIAS_EXPECTATIONS) {
  const cfg = KERNEL_CONFIGS.attention[name];
  assert.ok(cfg, `missing registry entry ${name}`);
  assert.deepEqual(cfg.workgroupSize, wg, `${name} workgroupSize`);
  assert.equal(cfg.variantMetadata?.queryBlockSize, qBlock, `${name} queryBlockSize`);
  assert.equal(cfg.variantMetadata?.requiredShared, reqShared, `${name} requiredShared`);
}

const layout = device.createBindGroupLayout({
  entries: Array.from({ length: 7 }, (_, binding) => ({
    binding,
    visibility: GPUShaderStage.COMPUTE,
    buffer: { type: binding === 0 ? 'uniform' : binding === 4 ? 'storage' : 'read-only-storage' },
  })),
});
const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });

const VARIANTS = [
  { name: 'prefill_small', fixedHeadDim: null, f16Q: false, f16KV: false, f16Out: false, twoSided: false },
  { name: 'prefill_small_f16kv', fixedHeadDim: null, f16Q: false, f16KV: true, f16Out: false, twoSided: false },
  { name: 'prefill_small_f16', fixedHeadDim: null, f16Q: true, f16KV: true, f16Out: true, twoSided: false },
  { name: 'prefill_small_two_sided', fixedHeadDim: null, f16Q: false, f16KV: false, f16Out: false, twoSided: true },
  { name: 'prefill_head128_f16kv', fixedHeadDim: 128, f16Q: false, f16KV: true, f16Out: false, twoSided: false },
];

const COMMON_CASES = [
  { id: 'tail_q1_k7_causal', d: 128, q: 1, k: 7, h: 4, kvh: 2, causal: 1, startPos: 6 },
  { id: 'tail_q17_k9_causal', d: 128, q: 17, k: 9, h: 2, kvh: 1, causal: 1, startPos: 0 },
  { id: 'tail_q33_k39_causal', d: 128, q: 33, k: 39, h: 4, kvh: 1, causal: 1, startPos: 6 },
  { id: 'causal_uint32_max_start_pos', d: 128, q: 1, k: 7, h: 2, kvh: 1, causal: 1, startPos: 0xffffffff },
  { id: 'decode_q1_long_kv1024_causal', d: 128, q: 1, k: 1024, h: 4, kvh: 2, causal: 1, startPos: 1023 },
  { id: 'decode_q1_long_kv1024_sw128', d: 128, q: 1, k: 1024, h: 4, kvh: 2, causal: 1, startPos: 1023, slidingWindow: 128 },
  { id: 'partial_masked_kv_start_gt_start_pos', d: 128, q: 19, k: 25, h: 2, kvh: 1, causal: 1, startPos: 10, kvStart: 20 },
  { id: 'fully_masked_kv_start_gt_all_q', d: 128, q: 17, k: 15, h: 2, kvh: 1, causal: 1, startPos: 0, kvStart: 50 },
  { id: 'zero_kv_static', d: 128, q: 17, k: 0, h: 2, kvh: 1, causal: 1, startPos: 0 },
  { id: 'zero_kv_dynamic', d: 128, q: 17, k: 0, uniformSeqLen: 99, kvLenSource: 1, h: 2, kvh: 1, causal: 0, startPos: 0 },
  { id: 'noncausal_dynamic_kv_smaller_than_uniform', d: 128, q: 17, k: 19, uniformSeqLen: 99, kvLenSource: 1, h: 2, kvh: 1, causal: 0, startPos: 0 },
  { id: 'dynamic_kv_larger_than_uniform', d: 128, q: 19, k: 27, uniformSeqLen: 5, kvLenSource: 1, h: 2, kvh: 1, causal: 1, startPos: 8 },
  { id: 'sliding_window_dense', d: 128, q: 33, k: 67, h: 2, kvh: 1, causal: 1, startPos: 34, slidingWindow: 19 },
  { id: 'ring_layout', d: 128, q: 17, k: 29, h: 2, kvh: 1, causal: 1, startPos: 40, kvStart: 28, slidingWindow: 29, kvLayout: 1 },
  { id: 'paged_layout', d: 128, q: 19, k: 37, h: 2, kvh: 1, causal: 1, startPos: 26, kvStart: 11, pageSize: 8, kvLayout: 2 },
  { id: 'softcap_50', d: 128, q: 19, k: 37, h: 2, kvh: 1, causal: 1, startPos: 18, softcap: 50.0, qScale: 4.5, kScale: 4.5 },
  { id: 'long_rising_scores_1024', d: 128, q: 17, k: 1024, h: 2, kvh: 1, causal: 1, startPos: 1007, mode: 'rising' },
  { id: 'unseen_inf_masked', d: 128, q: 17, k: 40, h: 2, kvh: 1, causal: 1, startPos: 23, slidingWindow: 15, mode: 'unseen_inf' },
  { id: 'active_p0_broken_value', d: 128, q: 17, k: 24, h: 2, kvh: 1, causal: 1, startPos: 7, mode: 'active_p0_inf_v' },
  { id: 'active_broken_key_partial', d: 128, q: 17, k: 24, h: 2, kvh: 1, causal: 1, startPos: 7, mode: 'partial_inf_k' },
];

// True non-multiple-of-4 head_dim tails (with odd head counts / odd row strides) + standard head_dims for attention_small*.
const SMALL_HEAD_DIM_CASES = [
  { id: 'odd_hd1_multihead', d: 1, q: 17, k: 19, h: 3, kvh: 1, causal: 1, startPos: 2 },
  { id: 'odd_hd3_multihead', d: 3, q: 33, k: 25, h: 3, kvh: 1, causal: 0, startPos: 0 },
  { id: 'odd_hd63_multihead', d: 63, q: 19, k: 23, h: 3, kvh: 1, causal: 1, startPos: 4 },
  { id: 'odd_hd65_multihead', d: 65, q: 33, k: 39, h: 3, kvh: 1, causal: 1, startPos: 6 },
  { id: 'hd80_noncausal', d: 80, q: 17, k: 29, h: 4, kvh: 2, causal: 0, startPos: 0 },
  { id: 'hd96_causal', d: 96, q: 19, k: 25, h: 4, kvh: 2, causal: 1, startPos: 6 },
  { id: 'odd_hd127_multihead', d: 127, q: 17, k: 19, h: 3, kvh: 1, causal: 1, startPos: 2 },
  { id: 'odd_hd255_multihead', d: 255, q: 17, k: 19, h: 3, kvh: 1, causal: 1, startPos: 2 },
  { id: 'hd256_decode_q1_kv1024', d: 256, q: 1, k: 1024, h: 4, kvh: 2, causal: 1, startPos: 1023 },
];

// Two-sided non-causal window cases: W=1, shifted kv_start, right-edge W-1/W across 8-key & 32-query boundaries, fully masked right edge.
const TWO_SIDED_CASES = [
  { id: 'twosided_w1_shifted', d: 65, q: 35, k: 41, h: 3, kvh: 1, causal: 0, startPos: 10, kvStart: 7, slidingWindow: 1 },
  { id: 'twosided_w1_fully_masked_right', d: 64, q: 17, k: 15, h: 2, kvh: 1, causal: 0, startPos: 0, kvStart: 20, slidingWindow: 1 },
  { id: 'twosided_w13_cross_8k_32q', d: 65, q: 40, k: 64, h: 3, kvh: 1, causal: 0, startPos: 10, kvStart: 5, slidingWindow: 13 },
  { id: 'twosided_w8_exact_block_boundary', d: 128, q: 33, k: 49, h: 2, kvh: 1, causal: 0, startPos: 16, kvStart: 8, slidingWindow: 8 },
  { id: 'twosided_w9_right_edge_shifted', d: 80, q: 33, k: 45, h: 2, kvh: 1, causal: 0, startPos: 5, kvStart: 12, slidingWindow: 9 },
  { id: 'twosided_wide_window_uint32_max_q2', d: 1, q: 2, k: 2, h: 1, kvh: 1, causal: 0, startPos: 0, kvStart: 0, slidingWindow: 0xffffffff, mode: 'zero_qk_v13' },
  { id: 'twosided_wide_window_uint32_max_q3', d: 1, q: 3, k: 3, h: 1, kvh: 1, causal: 0, startPos: 0, kvStart: 0, slidingWindow: 0xffffffff },
  { id: 'twosided_wide_window_uint32_max_shifted', d: 65, q: 19, k: 23, h: 3, kvh: 1, causal: 0, startPos: 10, kvStart: 5, slidingWindow: 0xffffffff },
];

async function runCase(pipeline, v, c, seedOffset) {
  const owned = [];
  try {
    const D = v.fixedHeadDim ?? c.d;
    const H = c.h;
    const KVH = c.kvh;
    const qLen = c.q;
    const seqLen = c.k;
    const startPos = c.startPos ?? 0;
    const kvStart = c.kvStart ?? 0;
    const slidingWindow = c.slidingWindow ?? 0;
    const softcap = c.softcap ?? 0;
    const kvLayout = c.kvLayout ?? 0;
    const pageSize = c.pageSize ?? 0;
    const kvLenSource = c.kvLenSource ?? 0;
    const uniformSeqLen = c.uniformSeqLen ?? seqLen;
    const scale = Math.fround(1 / Math.sqrt(D));

    const qRaw = new Float32Array(qLen * H * D);
    const kRaw = new Float32Array(Math.max(1, seqLen) * KVH * D);
    const vRaw = new Float32Array(Math.max(1, seqLen) * KVH * D);
    const qScale = c.qScale ?? 0.9;
    const kScale = c.kScale ?? 0.9;

    if (c.mode === 'rising') {
      qRaw.fill(1.0);
      for (let kp = 0; kp < seqLen; kp++) {
        const targetScore = -8.0 + (48.0 * kp) / Math.max(1, seqLen - 1);
        const kVal = targetScore / Math.sqrt(D);
        for (let kvh = 0; kvh < KVH; kvh++) {
          const base = (kp * KVH + kvh) * D;
          for (let d = 0; d < D; d++) {
            kRaw[base + d] = kVal;
            vRaw[base + d] = Math.sin((kp + 1) * 0.11 + (d + 1) * 0.03 + kvh) * 0.75;
          }
        }
      }
    } else if (c.mode === 'zero_qk_v13') {
      qRaw.fill(0.0);
      kRaw.fill(0.0);
      vRaw[0] = 1.0;
      vRaw[1] = 3.0;
    } else if (c.mode === 'active_p0_inf_v') {
      qRaw.fill(1.0);
      for (let kp = 0; kp < seqLen; kp++) {
        const kVal = kp === 0 ? -200.0 / Math.sqrt(D) : 8.0 / Math.sqrt(D);
        for (let kvh = 0; kvh < KVH; kvh++) {
          const base = (kp * KVH + kvh) * D;
          for (let d = 0; d < D; d++) {
            kRaw[base + d] = kVal;
            vRaw[base + d] = kp === 0 ? Number.POSITIVE_INFINITY : 1.0 + Math.sin(d * 0.1) * 0.25;
          }
        }
      }
    } else {
      for (let i = 0; i < qRaw.length; i++) qRaw[i] = Math.fround(Math.sin((i + 1) * 0.17 + seedOffset) * qScale);
      for (let i = 0; i < seqLen * KVH * D; i++) {
        kRaw[i] = Math.fround(Math.cos((i + 1) * 0.13 - seedOffset) * kScale);
        vRaw[i] = Math.fround(Math.sin((i + 1) * 0.09 + seedOffset * 0.5) * 0.85);
      }
      if (c.mode === 'unseen_inf') {
        for (let kp = 0; kp <= 8; kp++) {
          const start = kp * KVH * D;
          kRaw.fill(Number.POSITIVE_INFINITY, start, start + KVH * D);
          vRaw.fill(Number.POSITIVE_INFINITY, start, start + KVH * D);
        }
      } else if (c.mode === 'partial_inf_k') {
        const start = 10 * KVH * D;
        kRaw.fill(Number.POSITIVE_INFINITY, start, start + KVH * D);
      }
    }

    const qPacked = v.f16Q ? packF16(qRaw) : { u16: null, eff: qRaw };
    const kPacked = v.f16KV ? packF16(kRaw) : { u16: null, eff: kRaw };
    const vPacked = v.f16KV ? packF16(vRaw) : { u16: null, eff: vRaw };

    let physRows = Math.max(1, kvStart + seqLen);
    let pageTable = new Uint32Array([0, 1, 2, 3]);
    if (kvLayout === 1) {
      physRows = slidingWindow;
    } else if (kvLayout === 2) {
      const numPages = Math.max(1, Math.ceil((kvStart + seqLen) / pageSize));
      pageTable = Uint32Array.from({ length: numPages }, (_, i) => numPages - 1 - i);
      physRows = numPages * pageSize;
    }

    const kPhys = v.f16KV
      ? new Uint16Array(Math.ceil((physRows * KVH * D) / 2) * 2)
      : new Float32Array(physRows * KVH * D);
    const vPhys = v.f16KV
      ? new Uint16Array(Math.ceil((physRows * KVH * D) / 2) * 2)
      : new Float32Array(physRows * KVH * D);
    const kSrc = v.f16KV ? kPacked.u16 : kRaw;
    const vSrc = v.f16KV ? vPacked.u16 : vRaw;
    for (let kp = 0; kp < seqLen; kp++) {
      const absKey = kvStart + kp;
      let dstRow = absKey;
      if (kvLayout === 1) dstRow = absKey % slidingWindow;
      else if (kvLayout === 2) {
        const pIdx = Math.floor(absKey / pageSize);
        dstRow = pageTable[pIdx] * pageSize + (absKey - pIdx * pageSize);
      }
      const src = kp * KVH * D;
      const dst = dstRow * KVH * D;
      kPhys.set(kSrc.subarray(src, src + KVH * D), dst);
      vPhys.set(vSrc.subarray(src, src + KVH * D), dst);
    }

    const uBufData = new ArrayBuffer(64);
    const dv = new DataView(uBufData);
    dv.setUint32(0, H, true);
    dv.setUint32(4, KVH, true);
    dv.setUint32(8, D, true);
    dv.setUint32(12, uniformSeqLen, true);
    dv.setUint32(16, qLen, true);
    dv.setFloat32(20, scale, true);
    dv.setUint32(24, c.causal, true);
    dv.setUint32(28, startPos, true);
    dv.setFloat32(32, softcap, true);
    dv.setUint32(36, slidingWindow, true);
    dv.setUint32(40, kvLenSource, true);
    dv.setUint32(44, kvStart, true);
    dv.setUint32(48, pageSize, true);
    dv.setUint32(52, kvLayout, true);
    dv.setUint32(56, 0, true);

    const outCount = qLen * H * D;
    const outBuf = makePoisonedOut(outCount, v.f16Out, owned);
    const buffers = [
      makeBuf(new Uint8Array(uBufData), owned, UNIFORM_USAGE),
      makeBuf(v.f16Q ? qPacked.u16 : qRaw, owned),
      makeBuf(kPhys, owned),
      makeBuf(vPhys, owned),
      outBuf,
      makeBuf(new Uint32Array([seqLen, 0, 0, 0]), owned),
      makeBuf(pageTable, owned),
    ];

    const bg = device.createBindGroup({
      layout,
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const wgX = (Math.ceil(qLen / 32) + 1) * H;
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(wgX, 1, 1);
    pass.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();

    const readBytes = Math.ceil(((outCount + CANARY_COUNT) * (v.f16Out ? 2 : 4)) / 4) * 4;
    const rawOut = await readBuffer(outBuf, readBytes);
    const got = v.f16Out
      ? Float32Array.from(new Uint16Array(rawOut, 0, outCount), float16ToFloat32)
      : new Float32Array(rawOut, 0, outCount);

    if (v.f16Out) {
      const tail = new Uint16Array(rawOut, 0, outCount + CANARY_COUNT);
      for (let i = 0; i < CANARY_COUNT; i++) {
        assert.equal(tail[outCount + i], CANARY_F16, `${v.name}/${c.id}: f16 canary ${i} corrupted`);
      }
    } else {
      const tail = new Float32Array(rawOut, outCount * 4, CANARY_COUNT);
      for (let i = 0; i < CANARY_COUNT; i++) {
        assert.equal(tail[i], CANARY_F32, `${v.name}/${c.id}: f32 canary ${i} corrupted`);
      }
    }

    const ref = attentionCpuF64({
      q: qPacked.eff,
      k: kPacked.eff,
      v: vPacked.eff,
      numHeads: H,
      numKvHeads: KVH,
      headDim: D,
      queryLen: qLen,
      seqLen,
      scale,
      isCausal: c.causal === 1,
      startPos,
      softcap,
      slidingWindow,
      kvStart,
      twoSided: v.twoSided,
    });

    const tol = v.f16Out ? 2e-3 : 5e-5;
    let worst = 0;
    for (let i = 0; i < outCount; i++) {
      const expected = ref[i];
      const actual = got[i];
      if (!Number.isFinite(expected)) {
        assert.ok(!Number.isFinite(actual), `${v.name}/${c.id}[${i}]: expected non-finite, got ${actual}`);
      } else {
        assert.ok(Number.isFinite(actual), `${v.name}/${c.id}[${i}]: expected ${expected}, got non-finite ${actual}`);
        const err = Math.abs(actual - expected);
        assert.ok(err <= tol + tol * Math.abs(expected), `${v.name}/${c.id}[${i}]: got=${actual} want=${expected} err=${err}`);
        if (err > worst) worst = err;
      }
    }
    return { got, worst };
  } finally {
    owned.forEach((buf) => buf.destroy());
  }
}

const pipelines = new Map();
const summary = {};

try {
  for (const v of VARIANTS) {
    const cfg = KERNEL_CONFIGS.attention[v.name];
    const code = await fs.readFile(new URL(`../../src/gpu/kernels/${cfg.shaderFile}`, import.meta.url), 'utf8');
    const module = device.createShaderModule({ code });
    const pipeline = await device.createComputePipelineAsync({
      layout: pipelineLayout,
      compute: { module, entryPoint: cfg.entryPoint },
    });
    pipelines.set(v.name, pipeline);

    const caseList = [
      ...COMMON_CASES,
      ...(v.fixedHeadDim === null ? SMALL_HEAD_DIM_CASES : []),
      ...(v.twoSided ? TWO_SIDED_CASES : []),
    ];
    let worstFiniteErr = 0;
    for (let ci = 0; ci < caseList.length; ci++) {
      const { worst } = await runCase(pipeline, v, caseList[ci], ci + 1);
      if (worst > worstFiniteErr) worstFiniteErr = worst;
    }
    summary[v.name] = { cases: caseList.length, worstFiniteErr: Number(worstFiniteErr.toExponential(3)) };
  }

  // Contrast one-sided vs two-sided non-causal sliding window on identical inputs:
  // two-sided clips future keys at |absQ - absK| >= W, while one-sided does NOT right-clip.
  const contrastCase = { id: 'one_vs_two_sided_contrast', d: 65, q: 40, k: 64, h: 3, kvh: 1, causal: 0, startPos: 10, kvStart: 5, slidingWindow: 13 };
  const oneRes = await runCase(pipelines.get('prefill_small'), VARIANTS[0], contrastCase, 99);
  const twoRes = await runCase(pipelines.get('prefill_small_two_sided'), VARIANTS[3], contrastCase, 99);
  let maxDiffOneVsTwo = 0;
  for (let i = 0; i < oneRes.got.length; i++) {
    maxDiffOneVsTwo = Math.max(maxDiffOneVsTwo, Math.abs(oneRes.got[i] - twoRes.got[i]));
  }
  assert.ok(maxDiffOneVsTwo > 1e-2, `one-sided vs two-sided noncausal must differ on future keys, got ${maxDiffOneVsTwo}`);

  assert.deepEqual(gpuErrors, [], `WebGPU validation errors: ${gpuErrors.join('; ')}`);
  console.log(JSON.stringify({ test: 'attention-small-head128-2d-gpu', passed: true, aliasesChecked: ALIAS_EXPECTATIONS.length, maxDiffOneVsTwo: Number(maxDiffOneVsTwo.toExponential(3)), summary }));
} finally {
  destroyDevice();
  releaseNodeWebGPU();
}
