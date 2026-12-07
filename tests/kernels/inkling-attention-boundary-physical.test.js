import assert from 'node:assert/strict';
import { bootstrapNodeWebGPU } from '../../src/tooling/node-webgpu.js';
import { initDevice, getDevice } from '../../src/gpu/device.js';
import { runInklingAttention } from '../../src/gpu/kernels/inkling-ops.js';

const boot = await bootstrapNodeWebGPU();
assert.equal(boot.ok, true, `Physical WebGPU required: ${boot.detail ?? 'unavailable'}`);
await initDevice();
const device = getDevice();
assert.ok(device);

function uploadF32(arr) {
  const data = arr instanceof Float32Array ? arr : new Float32Array(arr);
  const buf = device.createBuffer({
    size: Math.max(4, data.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  device.queue.writeBuffer(buf, 0, data);
  return buf;
}

async function readF32(buf, count) {
  const byteLength = count * 4;
  const staging = device.createBuffer({
    size: byteLength,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, staging, 0, byteLength);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  return out;
}

// Reference CPU calculation for exact single-query attention with relative bias and sink.
function refAttention({ q, k, v, relState, relProj, sink, qPos, isSliding, windowSize, relExtent, headDim, dRel }) {
  const kStart = isSliding && qPos + 1 > windowSize ? qPos + 1 - windowSize : 0;
  const kEnd = qPos + 1;
  const scale = 1 / Math.sqrt(headDim);
  const scores = [];
  for (let kp = kStart; kp < kEnd; kp += 1) {
    let dot = 0;
    for (let d = 0; d < headDim; d += 1) dot += q[d] * k[kp * headDim + d];
    let score = dot * scale;
    const dist = qPos - kp;
    if (dist < relExtent) {
      let rb = 0;
      for (let r = 0; r < dRel; r += 1) rb += relState[r] * relProj[r * relExtent + dist];
      score += rb;
    }
    scores.push(score);
  }
  let maxVal = sink;
  for (const s of scores) maxVal = Math.max(maxVal, s);
  let denom = Math.exp(sink - maxVal);
  const weights = scores.map((s) => {
    const e = Math.exp(s - maxVal);
    denom += e;
    return e;
  });
  const out = new Float32Array(headDim);
  for (let i = 0; i < scores.length; i += 1) {
    const kp = kStart + i;
    const w = weights[i] / denom;
    for (let d = 0; d < headDim; d += 1) out[d] += w * v[kp * headDim + d];
  }
  return out;
}

// Boundary test at exact backward distances d = 1023 and d = 1024 (rel_extent = 1024, window_size = 1024).
const headDim = 4;
const dRel = 2;
const relExtent = 1024;
const windowSize = 1024;
const kvLen = 1025; // positions 0..1024; at q_pos = 1024: k_pos=0 has d=1024, k_pos=1 has d=1023!

const qArr = new Float32Array([1, 0, 0, 0]);
const kArr = new Float32Array(kvLen * headDim);
const vArr = new Float32Array(kvLen * headDim);
// Key 0 (d = 1024): strong match with Q and distinctive value [10, 0, 0, 0].
kArr[0 * headDim + 0] = 6.0;
vArr[0 * headDim + 0] = 10.0;
// Key 1 (d = 1023): moderate match with Q and distinctive value [0, 5, 0, 0].
kArr[1 * headDim + 0] = 2.0;
vArr[1 * headDim + 1] = 5.0;
// Key 1024 (d = 0): baseline match and value [0, 0, 1, 0].
kArr[1024 * headDim + 0] = 1.0;
vArr[1024 * headDim + 2] = 1.0;

const relStateArr = new Float32Array([1.0, 0.5]);
const relProjArr = new Float32Array(dRel * relExtent);
// Strong positive relative bias at d = 1023 (last valid distance); zero outside [0, 1024).
relProjArr[0 * relExtent + 1023] = 4.0;
relProjArr[1 * relExtent + 1023] = 2.0;
const sinkArr = new Float32Array([-2.0]);

const qBuf = uploadF32(qArr);
const kFullBuf = uploadF32(kArr.subarray(0, 1024 * headDim));
const vFullBuf = uploadF32(vArr.subarray(0, 1024 * headDim));
const kNewBuf = uploadF32(kArr.subarray(1024 * headDim, 1025 * headDim));
const vNewBuf = uploadF32(vArr.subarray(1024 * headDim, 1025 * headDim));
const relStateBuf = uploadF32(relStateArr);
const relProjBuf = uploadF32(relProjArr);
const sinkBuf = uploadF32(sinkArr);

// 1. Full attention at q_pos = 1024: d=1024 has rel_bias=0, STILL participates! d=1023 gets rel_bias=+5.0!
const fullTensor = await runInklingAttention(null, {
  qBuf,
  kCache: kFullBuf,
  vCache: vFullBuf,
  kNew: kNewBuf,
  vNew: vNewBuf,
  relStates: relStateBuf,
  relProj: relProjBuf,
  sinks: sinkBuf,
}, {
  numTokens: 1,
  startPos: 1024,
  numHeads: 1,
  numKVHeads: 1,
  headDim,
  kvCapacity: 1024,
  windowSize,
  isSliding: false,
  isRing: false,
  dRel,
  relExtent,
});
const fullOut = await readF32(fullTensor.buffer, headDim);
const fullRef = refAttention({
  q: qArr, k: kArr, v: vArr, relState: relStateArr, relProj: relProjArr, sink: sinkArr[0],
  qPos: 1024, isSliding: false, windowSize, relExtent, headDim, dRel,
});
for (let d = 0; d < headDim; d += 1) {
  assert.ok(Math.abs(fullOut[d] - fullRef[d]) < 5e-5, `full dim ${d}: got ${fullOut[d]}, ref ${fullRef[d]}`);
}
// Key 0 (d=1024) MUST contribute significantly to fullOut[0] (proving full attention did NOT drop d=1024).
assert.ok(fullOut[0] > 0.1, `Expected full attention key at d=1024 to participate; got fullOut[0]=${fullOut[0]}`);
// Key 1 (d=1023) MUST contribute strongly via its +5.0 relative bias.
assert.ok(fullOut[1] > 1.0, `Expected relative bias at d=1023 to boost key 1; got fullOut[1]=${fullOut[1]}`);

// 2. Sliding attention in 1024-token ring at q_pos = 1024:
// Ring holds untouched past tokens 0..1023 before token 1024 is committed; kNew/vNew hold token 1024.
const kRingBuf = uploadF32(kArr.subarray(0, windowSize * headDim));
const vRingBuf = uploadF32(vArr.subarray(0, windowSize * headDim));

const slidingTensor = await runInklingAttention(null, {
  qBuf,
  kCache: kRingBuf,
  vCache: vRingBuf,
  kNew: kNewBuf,
  vNew: vNewBuf,
  relStates: relStateBuf,
  relProj: relProjBuf,
  sinks: sinkBuf,
}, {
  numTokens: 1,
  startPos: 1024,
  numHeads: 1,
  numKVHeads: 1,
  headDim,
  kvCapacity: windowSize,
  windowSize,
  isSliding: true,
  isRing: true,
  dRel,
  relExtent,
});
const slidingOut = await readF32(slidingTensor.buffer, headDim);
const slidingRef = refAttention({
  q: qArr, k: kArr, v: vArr, relState: relStateArr, relProj: relProjArr, sink: sinkArr[0],
  qPos: 1024, isSliding: true, windowSize, relExtent, headDim, dRel,
});
for (let d = 0; d < headDim; d += 1) {
  assert.ok(Math.abs(slidingOut[d] - slidingRef[d]) < 5e-5, `sliding dim ${d}: got ${slidingOut[d]}, ref ${slidingRef[d]}`);
}
// Key 0 (d=1024) MUST be completely excluded by sliding mask (value dim 0 == 0).
assert.ok(Math.abs(slidingOut[0]) < 1e-6, `Expected sliding mask to drop d=1024; got slidingOut[0]=${slidingOut[0]}`);
// Key 1 (d=1023) MUST still attend with its relative bias.
assert.ok(slidingOut[1] > 1.0, `Expected sliding key at d=1023 to remain active; got slidingOut[1]=${slidingOut[1]}`);

// 3. Sink absorption check: huge sink (+30) absorbs probability mass with zero value contribution.
const hugeSinkBuf = uploadF32([30.0]);
const sinkTensor = await runInklingAttention(null, {
  qBuf,
  kCache: kFullBuf,
  vCache: vFullBuf,
  kNew: kNewBuf,
  vNew: vNewBuf,
  relStates: relStateBuf,
  relProj: relProjBuf,
  sinks: hugeSinkBuf,
}, {
  numTokens: 1,
  startPos: 1024,
  numHeads: 1,
  numKVHeads: 1,
  headDim,
  kvCapacity: 1024,
  windowSize,
  isSliding: false,
  isRing: false,
  dRel,
  relExtent,
});
const sinkOut = await readF32(sinkTensor.buffer, headDim);
const sinkRef = refAttention({
  q: qArr, k: kArr, v: vArr, relState: relStateArr, relProj: relProjArr, sink: 30.0,
  qPos: 1024, isSliding: false, windowSize, relExtent, headDim, dRel,
});
for (let d = 0; d < headDim; d += 1) {
  assert.ok(Math.abs(sinkOut[d] - sinkRef[d]) < 1e-5, `sink dim ${d}: got ${sinkOut[d]}, ref ${sinkRef[d]}`);
  assert.ok(Math.abs(sinkOut[d]) < 1e-4, `Expected huge sink to absorb mass; got ${sinkOut[d]}`);
}

for (const b of [qBuf, kFullBuf, vFullBuf, kNewBuf, vNewBuf, kRingBuf, vRingBuf, relStateBuf, relProjBuf, sinkBuf, hugeSinkBuf, fullTensor.buffer, slidingTensor.buffer, sinkTensor.buffer]) {
  b.destroy();
}

// 4. Sliding-window wrap PAST 1,024 tokens through MixedGeometryKVCache (1,028 tokens -> overwrites ring slots 0..3).
const { MixedGeometryKVCache } = await import('../../src/inference/kv-cache/mixed-geometry.js');
const wrapTotalTokens = 1028;
const wrapK = new Float32Array(wrapTotalTokens * headDim);
const wrapV = new Float32Array(wrapTotalTokens * headDim);
for (let t = 0; t < wrapTotalTokens; t += 1) {
  wrapK[t * headDim + 0] = Math.sin(t * 0.013);
  wrapK[t * headDim + 1] = Math.cos(t * 0.017);
  wrapK[t * headDim + 2] = (t % 7) * 0.1;
  wrapK[t * headDim + 3] = 0.25;
  wrapV[t * headDim + 0] = (t % 13) * 0.2;
  wrapV[t * headDim + 1] = Math.cos(t * 0.011);
  wrapV[t * headDim + 2] = Math.sin(t * 0.019);
  wrapV[t * headDim + 3] = t * 0.001;
}
// Make dropped early positions (0..3) have huge keys/values so any wrap bug is glaringly obvious.
for (let t = 0; t < 4; t += 1) {
  wrapK[t * headDim + 0] = 20.0;
  wrapV[t * headDim + 0] = 500.0;
}
const wrapCache = new MixedGeometryKVCache({
  numLayers: 1,
  numHeads: 1,
  headDim,
  maxSeqLen: 2048,
  pageSize: 256,
  useGPU: true,
  kvDtype: 'f32',
  slidingWindow: windowSize,
  slidingLayerLayout: 'ring',
  layerTypes: ['sliding_attention'],
});
// Write tokens 0..1026 in uneven chunks crossing 1,024 wrap: [700, 325, 2] = 1027 tokens!
for (const [s, len] of [[0, 700], [700, 325], [1025, 2]]) {
  const kb = uploadF32(wrapK.subarray(s * headDim, (s + len) * headDim));
  const vb = uploadF32(wrapV.subarray(s * headDim, (s + len) * headDim));
  wrapCache.updateFromGPU(0, kb, vb, s, len);
  await device.queue.onSubmittedWorkDone();
  kb.destroy();
  vb.destroy();
}
// Now attend at q_pos = 1027 with token 1027 in kNew/vNew (ring holds 1024,1025,1026 at slots 0,1,2 and 3..1023 at slots 3..1023;
// valid sliding window is k_pos = 4..1027, so slot 3 holding dropped k_pos=3 MUST be excluded!).
const wrapQ = new Float32Array([0.9, -0.4, 0.3, 0.2]);
const wrapRelState = new Float32Array([0.6, -0.3]);
const wrapRelProj = new Float32Array(dRel * relExtent);
wrapRelProj[0 * relExtent + 1023] = 1.5;
wrapRelProj[1 * relExtent + 1023] = -0.8;
wrapRelProj[0 * relExtent + 0] = 0.4;
const wrapQBuf = uploadF32(wrapQ);
const wrapKNewBuf = uploadF32(wrapK.subarray(1027 * headDim, 1028 * headDim));
const wrapVNewBuf = uploadF32(wrapV.subarray(1027 * headDim, 1028 * headDim));
const wrapRelStateBuf = uploadF32(wrapRelState);
const wrapRelProjBuf = uploadF32(wrapRelProj);
const wrapSinkBuf = uploadF32([-0.5]);
const wrapBufs = wrapCache.getGPUBuffers(0);
const wrapOutTensor = await runInklingAttention(null, {
  qBuf: wrapQBuf,
  kCache: wrapBufs.keysGPU,
  vCache: wrapBufs.valuesGPU,
  kNew: wrapKNewBuf,
  vNew: wrapVNewBuf,
  relStates: wrapRelStateBuf,
  relProj: wrapRelProjBuf,
  sinks: wrapSinkBuf,
}, {
  numTokens: 1,
  startPos: 1027,
  numHeads: 1,
  numKVHeads: 1,
  headDim,
  kvCapacity: windowSize,
  windowSize,
  isSliding: true,
  isRing: true,
  dRel,
  relExtent,
});
const wrapOut = await readF32(wrapOutTensor.buffer, headDim);
const wrapRef = refAttention({
  q: wrapQ, k: wrapK, v: wrapV, relState: wrapRelState, relProj: wrapRelProj, sink: -0.5,
  qPos: 1027, isSliding: true, windowSize, relExtent, headDim, dRel,
});
for (let d = 0; d < headDim; d += 1) {
  assert.ok(Math.abs(wrapOut[d] - wrapRef[d]) < 5e-5, `wrap1028 dim ${d}: got ${wrapOut[d]}, ref ${wrapRef[d]}`);
}
for (const b of [wrapQBuf, wrapKNewBuf, wrapVNewBuf, wrapRelStateBuf, wrapRelProjBuf, wrapSinkBuf, wrapOutTensor.buffer]) {
  b.destroy();
}
wrapCache.destroy();

// 5. Split-K decode parity across F32/F16 KV, GQA, sliding-ring wrap, rel_extent boundary, and sinks.
function float32ToFloat16Bits(value) {
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  f32[0] = value;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >>> (1 - exp);
    return sign | ((mant + 0x1000) >>> 13);
  }
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | ((mant + 0x1000) >>> 13);
}

function float16BitsToFloat32(h) {
  const s = (h & 0x8000) << 16;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x3ff;
  const buf = new ArrayBuffer(4);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  if (e === 0) {
    u32[0] = m === 0 ? s : (f32[0] = (s ? -1 : 1) * m * 2 ** -24, u32[0]);
  } else if (e === 31) {
    u32[0] = s | 0x7f800000 | (m << 13);
  } else {
    u32[0] = s | ((e - 15 + 127) << 23) | (m << 13);
  }
  return f32[0];
}

function uploadF16FromF32(arr) {
  const f32 = arr instanceof Float32Array ? arr : new Float32Array(arr);
  const u16 = new Uint16Array(f32.length);
  const rounded = new Float32Array(f32.length);
  for (let i = 0; i < f32.length; i += 1) {
    u16[i] = float32ToFloat16Bits(f32[i]);
    rounded[i] = float16BitsToFloat32(u16[i]);
  }
  const byteLength = Math.max(4, Math.ceil(u16.byteLength / 4) * 4);
  const padded = new Uint8Array(byteLength);
  padded.set(new Uint8Array(u16.buffer));
  const buf = device.createBuffer({
    size: byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  device.queue.writeBuffer(buf, 0, padded);
  return { buf, rounded };
}

function refGqaAttention({ q, kCache, vCache, kNew, vNew, relStates, relProj, sinks, qPos, numHeads, numKVHeads, headDim, kvCapacity, windowSize, isSliding, isRing, dRel, relExtent }) {
  const kStart = isSliding && qPos + 1 > windowSize ? qPos + 1 - windowSize : 0;
  const kEnd = qPos + 1;
  const scale = 1 / Math.sqrt(headDim);
  const gqa = numHeads / numKVHeads;
  const kvStride = numKVHeads * headDim;
  const out = new Float32Array(numHeads * headDim);
  for (let h = 0; h < numHeads; h += 1) {
    const kvHead = Math.floor(h / gqa);
    const qBase = h * headDim;
    const rBase = h * dRel;
    const scores = [];
    const vals = [];
    for (let kp = kStart; kp < kEnd; kp += 1) {
      const fromNew = kp >= qPos;
      const physK = fromNew ? kp - qPos : (isRing ? kp % kvCapacity : kp);
      const kvBase = physK * kvStride + kvHead * headDim;
      const kSrc = fromNew ? kNew : kCache;
      const vSrc = fromNew ? vNew : vCache;
      let dot = 0;
      for (let d = 0; d < headDim; d += 1) dot += q[qBase + d] * kSrc[kvBase + d];
      let score = dot * scale;
      const dist = qPos - kp;
      if (dist < relExtent) {
        let rb = 0;
        for (let r = 0; r < dRel; r += 1) rb += relStates[rBase + r] * relProj[r * relExtent + dist];
        score += rb;
      }
      scores.push(score);
      vals.push(vSrc.subarray(kvBase, kvBase + headDim));
    }
    let maxVal = sinks[h];
    for (const s of scores) maxVal = Math.max(maxVal, s);
    let denom = Math.exp(sinks[h] - maxVal);
    const weights = scores.map((s) => {
      const e = Math.exp(s - maxVal);
      denom += e;
      return e;
    });
    for (let i = 0; i < scores.length; i += 1) {
      const w = weights[i] / denom;
      for (let d = 0; d < headDim; d += 1) out[qBase + d] += w * vals[i][d];
    }
  }
  return out;
}

const gqaHeads = 6;
const gqaKVHeads = 2;
const gqaHeadDim = 128;
const gqaDRel = 16;
const gqaRelExtent = 1024;
const gqaWindow = 1024;
const gqaCap = 1050;
const gqaKVStride = gqaKVHeads * gqaHeadDim;

const fill = (len, scale, offset = 0) => {
  const out = new Float32Array(len);
  for (let i = 0; i < len; i += 1) out[i] = Math.sin((i + offset) * 0.031 + 0.17) * scale;
  return out;
};

const gqaQ = fill(gqaHeads * gqaHeadDim, 0.7, 3);
const gqaKCache = fill(gqaCap * gqaKVStride, 0.5, 19);
const gqaVCache = fill(gqaCap * gqaKVStride, 0.6, 53);
const gqaKNew = fill(gqaKVStride, 0.7, 97);
const gqaVNew = fill(gqaKVStride, 0.6, 131);
const gqaRelState = fill(gqaHeads * gqaDRel, 0.4, 211);
const gqaRelProj = fill(gqaDRel * gqaRelExtent, 0.2, 307);
const gqaSinks = new Float32Array([-30.0, -2.0, 0.0, 1.2, 30.0, -0.75]);

for (const kvDtype of ['f32', 'f16']) {
  const gQ = uploadF32(gqaQ);
  const kUp = kvDtype === 'f16' ? uploadF16FromF32(gqaKCache) : { buf: uploadF32(gqaKCache), rounded: gqaKCache };
  const vUp = kvDtype === 'f16' ? uploadF16FromF32(gqaVCache) : { buf: uploadF32(gqaVCache), rounded: gqaVCache };
  const gKC = kUp.buf;
  const gVC = vUp.buf;
  const gKN = uploadF32(gqaKNew);
  const gVN = uploadF32(gqaVNew);
  const gRS = uploadF32(gqaRelState);
  const gRP = uploadF32(gqaRelProj);
  const gS = uploadF32(gqaSinks);
  const tol = 5e-5;
  for (const cfg of [
    { startPos: 63, isSliding: false, isRing: false },
    { startPos: 127, isSliding: true, isRing: true },
    { startPos: 256, isSliding: false, isRing: false },
    { startPos: 1024, isSliding: false, isRing: false },
    { startPos: 1024, isSliding: true, isRing: true },
  ]) {
    const outTensor = await runInklingAttention(null, {
      qBuf: gQ, kCache: gKC, vCache: gVC, kNew: gKN, vNew: gVN, relStates: gRS, relProj: gRP, sinks: gS,
    }, {
      numTokens: 1,
      startPos: cfg.startPos,
      numHeads: gqaHeads,
      numKVHeads: gqaKVHeads,
      headDim: gqaHeadDim,
      kvCapacity: cfg.isRing ? gqaWindow : gqaCap,
      windowSize: gqaWindow,
      isSliding: cfg.isSliding,
      isRing: cfg.isRing,
      dRel: gqaDRel,
      relExtent: gqaRelExtent,
      kvDtype,
    });
    const actual = await readF32(outTensor.buffer, gqaHeads * gqaHeadDim);
    const expected = refGqaAttention({
      q: gqaQ, kCache: kUp.rounded, vCache: vUp.rounded, kNew: gqaKNew, vNew: gqaVNew,
      relStates: gqaRelState, relProj: gqaRelProj, sinks: gqaSinks,
      qPos: cfg.startPos, numHeads: gqaHeads, numKVHeads: gqaKVHeads, headDim: gqaHeadDim,
      kvCapacity: cfg.isRing ? gqaWindow : gqaCap, windowSize: gqaWindow,
      isSliding: cfg.isSliding, isRing: cfg.isRing, dRel: gqaDRel, relExtent: gqaRelExtent,
    });
    for (let i = 0; i < actual.length; i += 1) {
      assert.ok(Math.abs(actual[i] - expected[i]) < tol,
        `split-k ${kvDtype} startPos=${cfg.startPos} sliding=${cfg.isSliding} idx=${i}: got ${actual[i]}, ref ${expected[i]}`);
    }
    outTensor.buffer.destroy();
  }
  for (const b of [gQ, gKC, gVC, gKN, gVN, gRS, gRP, gS]) b.destroy();
}

console.log('inkling-attention-boundary-physical.test: d=1023/1024 boundary + ring wrap past 1024 + sink + split-k parity passed');
process.exit(0);
