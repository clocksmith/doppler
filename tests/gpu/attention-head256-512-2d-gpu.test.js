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
  console.log(`attention-head256-512-2d-gpu: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
const caps = getKernelCapabilities();
if (!caps?.hasF16) {
  assert(!requireGpu, 'shader-f16 is required for head256/head512 f16kv attention');
  console.log('attention-head256-512-2d-gpu: skipped (no shader-f16)');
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
    const arr = new Uint16Array(count + CANARY_COUNT);
    arr.fill(0x7e00, 0, count);
    arr.fill(CANARY_F16, count);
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

function attentionCpuF64({ q, k, v, numHeads, numKvHeads, headDim, queryLen, seqLen, scale, isCausal, startPos, softcap, slidingWindow, kvStart }) {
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

const layout = device.createBindGroupLayout({
  entries: Array.from({ length: 7 }, (_, binding) => ({
    binding,
    visibility: GPUShaderStage.COMPUTE,
    buffer: { type: binding === 0 ? 'uniform' : binding === 4 ? 'storage' : 'read-only-storage' },
  })),
});
const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });

const VARIANTS = [
  { name: 'prefill_head256_f16kv', headDim: 256, blockSize: 32, f16Q: false, f16Out: false },
  { name: 'prefill_head512_f16kv', headDim: 512, blockSize: 16, f16Q: false, f16Out: false },
  { name: 'prefill_head512_f16', headDim: 512, blockSize: 16, f16Q: true, f16Out: true },
];

const CASES = [
  { id: 'tail_q1_k7_causal', q: 1, k: 7, h: 4, kvh: 2, causal: 1, startPos: 6 },
  { id: 'tail_q1_k7_noncausal', q: 1, k: 7, h: 4, kvh: 2, causal: 0, startPos: 0 },
  { id: 'tail_q15_k9_causal', q: 15, k: 9, h: 2, kvh: 1, causal: 1, startPos: 0 },
  { id: 'tail_q17_k19_causal', q: 17, k: 19, h: 4, kvh: 2, causal: 1, startPos: 2 },
  { id: 'tail_q33_k39_causal', q: 33, k: 39, h: 4, kvh: 1, causal: 1, startPos: 6 },
  { id: 'tail_q65_k73_noncausal', q: 65, k: 73, h: 2, kvh: 1, causal: 0, startPos: 0 },
  { id: 'partial_masked_kv_start_gt_start_pos', q: 19, k: 25, h: 2, kvh: 1, causal: 1, startPos: 10, kvStart: 20 },
  { id: 'fully_masked_kv_start_gt_all_q', q: 17, k: 15, h: 2, kvh: 1, causal: 1, startPos: 0, kvStart: 50 },
  { id: 'zero_kv_static', q: 17, k: 0, h: 2, kvh: 1, causal: 1, startPos: 0 },
  { id: 'zero_kv_dynamic_differs_from_uniform', q: 17, k: 0, uniformSeqLen: 99, kvLenSource: 1, h: 2, kvh: 1, causal: 1, startPos: 0 },
  { id: 'dynamic_kv_smaller_than_uniform', q: 17, k: 19, uniformSeqLen: 99, kvLenSource: 1, h: 2, kvh: 1, causal: 1, startPos: 2 },
  { id: 'dynamic_kv_larger_than_uniform', q: 19, k: 27, uniformSeqLen: 5, kvLenSource: 1, h: 2, kvh: 1, causal: 1, startPos: 8 },
  { id: 'sliding_window_dense', q: 33, k: 67, h: 2, kvh: 1, causal: 1, startPos: 34, slidingWindow: 19 },
  { id: 'sliding_window_kv_start', q: 19, k: 41, h: 2, kvh: 1, causal: 1, startPos: 60, kvStart: 25, slidingWindow: 17 },
  { id: 'ring_layout', q: 17, k: 29, h: 2, kvh: 1, causal: 1, startPos: 40, kvStart: 28, slidingWindow: 29, kvLayout: 1 },
  { id: 'paged_layout', q: 19, k: 37, h: 2, kvh: 1, causal: 1, startPos: 26, kvStart: 11, pageSize: 8, kvLayout: 2 },
  { id: 'softcap_50', q: 19, k: 37, h: 2, kvh: 1, causal: 1, startPos: 18, softcap: 50.0, qScale: 4.5, kScale: 4.5 },
  { id: 'long_rising_scores_1024', q: 17, k: 1024, h: 2, kvh: 1, causal: 1, startPos: 1007, mode: 'rising' },
  { id: 'unseen_inf_masked', q: 17, k: 40, h: 2, kvh: 1, causal: 1, startPos: 23, slidingWindow: 15, mode: 'unseen_inf' },
  { id: 'active_p0_broken_value', q: 17, k: 24, h: 2, kvh: 1, causal: 1, startPos: 7, mode: 'active_p0_inf_v' },
  { id: 'active_broken_key_partial', q: 17, k: 24, h: 2, kvh: 1, causal: 1, startPos: 7, mode: 'partial_inf_k' },
];

const summary = {};

try {
  for (const v of VARIANTS) {
    const cfg = KERNEL_CONFIGS.attention[v.name];
    assert.ok(cfg, `missing registry config for ${v.name}`);
    assert.equal(cfg.variantMetadata.queryBlockSize, v.blockSize);
    const code = await fs.readFile(new URL(`../../src/gpu/kernels/${cfg.shaderFile}`, import.meta.url), 'utf8');
    const module = device.createShaderModule({ code });
    const pipeline = await device.createComputePipelineAsync({
      layout: pipelineLayout,
      compute: { module, entryPoint: cfg.entryPoint },
    });

    let worstFiniteErr = 0;

    for (let ci = 0; ci < CASES.length; ci++) {
      const c = CASES[ci];
      const owned = [];
      try {
        const D = v.headDim;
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
          for (let i = 0; i < qRaw.length; i++) qRaw[i] = Math.fround(Math.sin((i + 1) * 0.17 + ci) * qScale);
          for (let i = 0; i < seqLen * KVH * D; i++) {
            kRaw[i] = Math.cos((i + 1) * 0.13 - ci) * kScale;
            vRaw[i] = Math.sin((i + 1) * 0.09 + ci * 0.5) * 0.85;
          }
          if (c.mode === 'unseen_inf') {
            // absQ >= 23, window = 15 -> oldest visible abs key is 23 - 15 + 1 = 9; keys 0..8 are unseen by all queries
            for (let kp = 0; kp <= 8; kp++) {
              const start = kp * KVH * D;
              kRaw.fill(Number.POSITIVE_INFINITY, start, start + KVH * D);
              vRaw.fill(Number.POSITIVE_INFINITY, start, start + KVH * D);
            }
          } else if (c.mode === 'partial_inf_k') {
            // startPos = 7 -> absQ = 7..23. Key 10 is unseen by q = 0..2 (absQ 7..9) and seen by q = 3..16 (absQ 10..23)
            const start = 10 * KVH * D;
            kRaw.fill(Number.POSITIVE_INFINITY, start, start + KVH * D);
          }
        }

        const qPacked = v.f16Q ? packF16(qRaw) : { u16: null, eff: qRaw };
        const kPacked = packF16(kRaw);
        const vPacked = packF16(vRaw);

        // Place K/V according to layout (dense with kvStart, ring, or permuted paged)
        let physRows = Math.max(1, kvStart + seqLen);
        let pageTable = new Uint32Array([0, 1, 2, 3]);
        if (kvLayout === 1) {
          physRows = slidingWindow;
        } else if (kvLayout === 2) {
          const numPages = Math.max(1, Math.ceil((kvStart + seqLen) / pageSize));
          pageTable = Uint32Array.from({ length: numPages }, (_, i) => numPages - 1 - i);
          physRows = numPages * pageSize;
        }

        const kPhys = new Uint16Array(Math.ceil((physRows * KVH * D) / 2) * 2);
        const vPhys = new Uint16Array(Math.ceil((physRows * KVH * D) / 2) * 2);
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
          kPhys.set(kPacked.u16.subarray(src, src + KVH * D), dst);
          vPhys.set(vPacked.u16.subarray(src, src + KVH * D), dst);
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
        const wgX = (Math.ceil(qLen / v.blockSize) + 1) * H; // over-dispatch by 1 query block
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wgX, 1, 1);
        pass.end();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();

        const rawOut = await readBuffer(outBuf, (outCount + CANARY_COUNT) * (v.f16Out ? 2 : 4));
        const got = v.f16Out
          ? Float32Array.from(new Uint16Array(rawOut, 0, outCount), float16ToFloat32)
          : new Float32Array(rawOut, 0, outCount);

        if (v.f16Out) {
          const tail = new Uint16Array(rawOut, outCount * 2, CANARY_COUNT);
          for (let i = 0; i < CANARY_COUNT; i++) {
            assert.equal(tail[i], CANARY_F16, `${v.name}/${c.id}: f16 canary ${i} corrupted`);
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
        });

        const tol = v.f16Out ? 2e-3 : 5e-5;
        for (let i = 0; i < outCount; i++) {
          const expected = ref[i];
          const actual = got[i];
          if (!Number.isFinite(expected)) {
            assert.ok(!Number.isFinite(actual), `${v.name}/${c.id}[${i}]: expected non-finite, got ${actual}`);
          } else {
            assert.ok(Number.isFinite(actual), `${v.name}/${c.id}[${i}]: expected ${expected}, got non-finite ${actual}`);
            const err = Math.abs(actual - expected);
            assert.ok(err <= tol + tol * Math.abs(expected), `${v.name}/${c.id}[${i}]: got=${actual} want=${expected} err=${err}`);
            if (err > worstFiniteErr) worstFiniteErr = err;
          }
        }
      } finally {
        owned.forEach((buf) => buf.destroy());
      }
    }

    summary[v.name] = { cases: CASES.length, worstFiniteErr: Number(worstFiniteErr.toExponential(3)) };
  }

  assert.deepEqual(gpuErrors, [], `WebGPU validation errors: ${gpuErrors.join('; ')}`);
  console.log(JSON.stringify({ test: 'attention-head256-512-2d-gpu', passed: true, summary }));
} finally {
  destroyDevice();
  releaseNodeWebGPU();
}
