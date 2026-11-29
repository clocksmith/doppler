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

console.log('inkling-attention-boundary-physical.test: d=1023/1024 boundary + ring wrap past 1024 + sink parity passed');
process.exit(0);
