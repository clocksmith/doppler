import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { isPublishedKernelDigest } from '../helpers/published-kernel-digests.js';
import { KERNEL_REF_CONTENT_DIGESTS } from '../../src/config/kernels/kernel-ref-digests.js';
import { getMatmulConfig } from '../../src/gpu/kernels/matmul-selection.js';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';

// =========================================================================
// 1. CPU-only contract checks (always run, even without GPU)
// =========================================================================

const KERNEL_FILE = 'fused_matmul_q4_batched_multicol_shared.wgsl';
const ENTRY = 'main';
const REF_KEY = `${KERNEL_FILE}#${ENTRY}`;
const PREVIOUS_DIGESTS = [
  'sha256:142817adcacb28750a92793996cd15c2d9fe13d03e0c2d0aadf3e674dc7a35d6',
  'sha256:3a8029f2420839afff9b63cc3303c5197766ce0b91fe7497006da1f916cb2103',
];

{
  const currentDigest = `sha256:${KERNEL_REF_CONTENT_DIGESTS[REF_KEY]}`;
  assert.ok(KERNEL_REF_CONTENT_DIGESTS[REF_KEY], `missing current digest for ${REF_KEY}`);
  for (const prev of PREVIOUS_DIGESTS) {
    assert.notEqual(currentDigest, prev, `${REF_KEY} digest should have rotated past ${prev}`);
    assert.equal(isPublishedKernelDigest({ kernel: KERNEL_FILE, entry: ENTRY }, prev), true);
  }
  assert.equal(isPublishedKernelDigest({ kernel: KERNEL_FILE, entry: ENTRY }, currentDigest), true);

  assert.equal(getMatmulConfig('q4_fused_batched_multicol_shared', { TILE_M: 2 }).variantMetadata.tileM, 2);
  assert.throws(() => getMatmulConfig('q4_fused_batched_multicol_shared', { TILE_M: 0 }), /TILE_M <= 4/);
  assert.throws(() => getMatmulConfig('q4_fused_batched_multicol_shared', { TILE_M: 5 }), /TILE_M <= 4/);
  assert.throws(() => getMatmulConfig('q4_fused_batched_multicol_shared', { COLS_PER_WG: 4 }), /COLS_PER_WG \* THREADS_PER_COL === WORKGROUP_X/);
}

const wgslSource = await fs.readFile(new URL(`../../src/gpu/kernels/${KERNEL_FILE}`, import.meta.url), 'utf8');
assert.doesNotMatch(wgslSource, /\benable\s+f16\b/, 'must remain core WGSL without shader-f16');
assert.doesNotMatch(wgslSource, /\benable\s+subgroups\b/, 'must remain core WGSL without subgroups');
assert.doesNotMatch(wgslSource, /\bunpack4xU8\b/, 'must remain portable without unpack4xU8');
assert.doesNotMatch(wgslSource, /select\([^;]*\bA\[/, 'must not use eager select() reads on A');

// =========================================================================
// 2. Physical WebGPU parity & contract tests (requires: [] — basic WebGPU)
// =========================================================================

const requireGpu = process.argv.includes('--require-gpu');
const { probeNodeGPU } = await import('../helpers/gpu-probe.js');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`matmul-q4k-batched-multicol-shared-gpu.test: skipped (${probe.reason})`);
  process.exit(0);
}

const { getDevice, destroyDevice } = await import('../../src/gpu/device.js');
const { readBuffer } = await import('../../src/memory/buffer-pool.js');
const { releaseNodeWebGPU } = await import('../../src/tooling/node-webgpu.js');

const device = getDevice();
const gpuErrors = [];
device.addEventListener('uncapturederror', (event) => gpuErrors.push(event.error.message));

const QK_K = 256;
const BLOCK_U32S = 36;
const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
const SENTINEL_F32 = -87654.25;
const SENTINEL_COUNT = 32;

const f32ViewBuf = new ArrayBuffer(4);
const f32View = new Float32Array(f32ViewBuf);
const i32View = new Int32Array(f32ViewBuf);
function toOrderedF32(value) {
  f32View[0] = value;
  const bits = i32View[0];
  return bits < 0 ? -(bits & 0x7fffffff) : bits;
}

function makeBuf(data, owned, usage = STORAGE, exactTight = false) {
  const byteLen = exactTight
    ? Math.max(4, Math.ceil(data.byteLength / 4) * 4)
    : Math.max(16, Math.ceil(data.byteLength / 4) * 4);
  const buf = device.createBuffer({ size: byteLen, usage });
  const padded = new Uint8Array(byteLen);
  padded.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  device.queue.writeBuffer(buf, 0, padded);
  owned.push(buf);
  return buf;
}

function makeUniform(M, N, K, alpha, numBlocksPerRow, owned) {
  const buf = new ArrayBuffer(32);
  const dv = new DataView(buf);
  dv.setUint32(0, M, true);
  dv.setUint32(4, N, true);
  dv.setUint32(8, K, true);
  dv.setFloat32(12, alpha, true);
  dv.setUint32(16, numBlocksPerRow, true);
  return makeBuf(new Uint8Array(buf), owned, UNIFORM);
}

function makeSentinelOut(M, N, owned) {
  const count = M * N;
  const total = Math.max(4, count + SENTINEL_COUNT);
  const arr = new Float32Array(total);
  arr.fill(Number.NaN, 0, count);
  arr.fill(SENTINEL_F32, count, count + SENTINEL_COUNT);
  return { buf: makeBuf(arr, owned), totalElements: total };
}

function makeActivationsF32(M, K, seed, options = {}) {
  const commonOffset = options.commonOffset ?? 0.0;
  const padPastK = options.padPastK === true;
  const extraRows = options.extraRows ?? 0;
  const totalRows = M + extraRows;
  const f64 = new Float64Array(M * K);

  // Tight layout is M * K elements; padded layout appends 1000.0 sentinel elements past K (for M=1)
  // or extra 1000.0 sentinel rows past M (for M>=1).
  const paddedElems = padPastK && extraRows === 0 && M === 1
    ? Math.max(4, Math.ceil(K / QK_K) * QK_K)
    : Math.max(1, totalRows * K + (padPastK ? QK_K : 0));
  const f32 = new Float32Array(paddedElems);
  f32.fill(1000.0);

  let s = (seed * 2246822519 + 3266489917) >>> 0;
  for (let m = 0; m < M; m++) {
    for (let k = 0; k < K; k++) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      const raw = commonOffset + (((s >>> 16) / 65535) - 0.5) * 0.6;
      const idx = m * K + k;
      f32[idx] = raw;
      f64[idx] = f32[idx];
    }
  }
  return { f32, f64 };
}

function getScaleMinCpu(scaleBytes, j) {
  if (j < 4) {
    return [scaleBytes[j] & 63, scaleBytes[j + 4] & 63];
  }
  const qj = scaleBytes[j + 4];
  const qLo = scaleBytes[j - 4];
  const qHi = scaleBytes[j];
  return [
    (qj & 0xf) | ((qLo >> 6) << 4),
    (qj >> 4) | ((qHi >> 6) << 4),
  ];
}

function makeQ4KWeightsAndRef(M, N, K, aF64, alpha, seed) {
  const numBlocks = Math.ceil(K / QK_K);
  const words = new Uint32Array(Math.max(36, N * numBlocks * BLOCK_U32S));
  const expectedF64 = new Float64Array(M * N);
  const absSumF64 = new Float64Array(M * N);
  let s = (seed * 2654435761 + 17) >>> 0;
  const nextByte = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s >>> 24) & 0xff;
  };
  const scaleBytes = new Uint8Array(12);
  const dequantCol = new Float64Array(K);

  for (let col = 0; col < N; col++) {
    for (let b = 0; b < numBlocks; b++) {
      const base = (col * numBlocks + b) * BLOCK_U32S;
      const dSign = ((col + b) & 1) === 0 ? 1.0 : -1.0;
      const dHalf = float32ToFloat16(dSign * (0.004 + (nextByte() / 255) * 0.02));
      const dminHalf = float32ToFloat16(0.002 + (nextByte() / 255) * 0.015);
      words[base] = (dHalf & 0xffff) | ((dminHalf & 0xffff) << 16);
      const d = float16ToFloat32(dHalf);
      const dmin = float16ToFloat32(dminHalf);

      for (let i = 0; i < 12; i++) scaleBytes[i] = nextByte();
      const dv = new DataView(scaleBytes.buffer);
      words[base + 1] = dv.getUint32(0, true);
      words[base + 2] = dv.getUint32(4, true);
      words[base + 3] = dv.getUint32(8, true);

      const scales = new Float64Array(8);
      const mins = new Float64Array(8);
      for (let j = 0; j < 8; j++) {
        const [sc, mn] = getScaleMinCpu(scaleBytes, j);
        scales[j] = d * sc;
        mins[j] = dmin * mn;
      }

      const kBase = b * QK_K;
      for (let p = 0; p < 4; p++) {
        const sEven = scales[2 * p];
        const mEven = mins[2 * p];
        const sOdd = scales[2 * p + 1];
        const mOdd = mins[2 * p + 1];
        const pairK = kBase + p * 64;
        for (let uIdx = 0; uIdx < 8; uIdx++) {
          const b0 = nextByte();
          const b1 = nextByte();
          const b2 = nextByte();
          const b3 = nextByte();
          words[base + 4 + p * 8 + uIdx] = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)) >>> 0;
          const bytes4 = [b0, b1, b2, b3];
          for (let lane = 0; lane < 4; lane++) {
            const qLo = bytes4[lane] & 0xf;
            const qHi = (bytes4[lane] >> 4) & 0xf;
            const kEven = pairK + uIdx * 4 + lane;
            if (kEven < K) dequantCol[kEven] = sEven * qLo - mEven;
            const kOdd = pairK + 32 + uIdx * 4 + lane;
            if (kOdd < K) dequantCol[kOdd] = sOdd * qHi - mOdd;
          }
        }
      }
    }

    for (let m = 0; m < M; m++) {
      let sum = 0.0;
      let absSum = 0.0;
      const aOff = m * K;
      for (let k = 0; k < K; k++) {
        const prod = aF64[aOff + k] * dequantCol[k];
        sum += prod;
        absSum += Math.abs(prod);
      }
      expectedF64[m * N + col] = sum * alpha;
      absSumF64[m * N + col] = absSum * Math.abs(alpha);
    }
  }
  return { words, numBlocks, expectedF64, absSumF64 };
}

const shaderModule = device.createShaderModule({ code: wgslSource, label: KERNEL_FILE });
const pipelineCache = new Map();
function getPipeline(constants) {
  const key = JSON.stringify(constants);
  let pipeline = pipelineCache.get(key);
  if (!pipeline) {
    pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: shaderModule,
        entryPoint: ENTRY,
        constants,
      },
    });
    pipelineCache.set(key, pipeline);
  }
  return pipeline;
}

async function runKernel({ constants = {}, M, N, K, alpha, aF32, bWords, numBlocks, dispatchGrid, tightA = false }) {
  const owned = [];
  try {
    const pipeline = getPipeline(constants);
    const uBuf = makeUniform(M, N, K, alpha, numBlocks, owned);
    const aBuf = makeBuf(aF32, owned, STORAGE, tightA);
    const bBuf = makeBuf(bWords, owned);
    const { buf: cBuf, totalElements } = makeSentinelOut(M, N, owned);

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: aBuf } },
        { binding: 2, resource: { buffer: bBuf } },
        { binding: 3, resource: { buffer: cBuf } },
      ],
    });

    const colsPerWg = constants.COLS_PER_WG ?? 8;
    const tileM = constants.TILE_M ?? 4;
    const gx = dispatchGrid ? dispatchGrid[0] : Math.ceil(N / colsPerWg);
    const gy = dispatchGrid ? dispatchGrid[1] : Math.ceil(M / tileM);
    const encoder = device.createCommandEncoder();
    if (gx > 0 && gy > 0) {
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(gx, gy, 1);
      pass.end();
    }
    device.queue.submit([encoder.finish()]);
    const raw = await readBuffer(cBuf, totalElements * 4);
    return new Float32Array(raw);
  } finally {
    for (const buf of owned) buf.destroy();
  }
}

function assertOutputParity(outF32, M, N, expectedF64, absSumF64, label) {
  const count = M * N;
  for (let i = 0; i < count; i++) {
    const got = outF32[i];
    assert.ok(Number.isFinite(got), `${label} idx=${i}: non-finite output ${got}`);
    const exp = Math.fround(expectedF64[i]);
    const ulpDiff = Math.abs(toOrderedF32(got) - toOrderedF32(exp));
    const absDiff = Math.abs(got - expectedF64[i]);
    const relTol = Math.max(1e-5, Math.abs(expectedF64[i]) * 1e-5, absSumF64[i] * 5e-6);
    assert.ok(
      ulpDiff <= 8 || absDiff <= relTol,
      `${label} idx=${i}: got=${got}, exp=${expectedF64[i]}, ulpDiff=${ulpDiff}, absDiff=${absDiff}, relTol=${relTol}`
    );
  }
  for (let s = 0; s < SENTINEL_COUNT; s++) {
    assert.equal(
      outF32[count + s],
      SENTINEL_F32,
      `${label}: sentinel at M*N+${s} overwritten (${outF32[count + s]})`
    );
  }
}

// =========================================================================
// 2a. Comprehensive shape matrix covering all M, N, and K values
// =========================================================================

const SHAPE_CASES = [
  { M: 1, N: 1, K: 1, alpha: 1.0 },
  { M: 3, N: 7, K: 31, alpha: 0.375 },
  { M: 4, N: 8, K: 32, alpha: 1.0 },
  { M: 5, N: 9, K: 33, alpha: 0.375 },
  { M: 7, N: 33, K: 129, alpha: 1.0 },
  { M: 3, N: 64, K: 255, alpha: 0.375 },
  { M: 4, N: 33, K: 256, alpha: 1.0 },
  { M: 5, N: 9, K: 257, alpha: 0.375 },
  { M: 7, N: 33, K: 512, alpha: 1.0 },
  { M: 3, N: 33, K: 513, alpha: 0.375 },
  { M: 4, N: 64, K: 768, alpha: 1.0 },
  { M: 5, N: 33, K: 1301, alpha: 0.375 },
  { M: 16, N: 64, K: 2048, alpha: 1.0 },
  { M: 3, N: 1027, K: 2049, alpha: 0.375 },
  // Full max-layout overlap check: M=4, N=33, K=5120 (all 8 cols x 4 rows x 16 lanes active, K>=4096)
  { M: 4, N: 33, K: 5120, alpha: 1.0 },
];

for (let idx = 0; idx < SHAPE_CASES.length; idx++) {
  const { M, N, K, alpha } = SHAPE_CASES[idx];
  const { f32, f64 } = makeActivationsF32(M, K, idx + 101, { padPastK: false });
  const { words, numBlocks, expectedF64, absSumF64 } = makeQ4KWeightsAndRef(M, N, K, f64, alpha, idx + 501);
  const out = await runKernel({
    M,
    N,
    K,
    alpha,
    aF32: f32,
    bWords: words,
    numBlocks,
    tightA: true,
  });
  assertOutputParity(out, M, N, expectedF64, absSumF64, `tight M=${M} N=${N} K=${K} alpha=${alpha}`);
}

// =========================================================================
// 2b. Nonzero 1000.0 padding past K AND extra 1000.0 rows past M
// =========================================================================

for (const { M, N, K } of [
  { M: 1, N: 9, K: 129 },
  { M: 3, N: 9, K: 257 },
  { M: 5, N: 17, K: 513 },
]) {
  const alpha = 0.375;
  const { f32, f64 } = makeActivationsF32(M, K, 2000 + M * 17 + K, { padPastK: true, extraRows: 4 });
  const { words, numBlocks, expectedF64, absSumF64 } = makeQ4KWeightsAndRef(M, N, K, f64, alpha, 3000 + M * 17 + K);
  const out = await runKernel({ M, N, K, alpha, aF32: f32, bWords: words, numBlocks });
  assertOutputParity(out, M, N, expectedF64, absSumF64, `padded-K-and-M M=${M} N=${N} K=${K}`);
}

// =========================================================================
// 2c. Large common-offset activation test (no catastrophic cancellation)
// =========================================================================

for (const K of [2048, 5120]) {
  const M = 4;
  const N = 33;
  const alpha = 1.0;
  const { f32, f64 } = makeActivationsF32(M, K, 4000 + K, { commonOffset: 1000.0 });
  const { words, numBlocks, expectedF64, absSumF64 } = makeQ4KWeightsAndRef(M, N, K, f64, alpha, 5000 + K);
  const out = await runKernel({ M, N, K, alpha, aF32: f32, bWords: words, numBlocks });
  assertOutputParity(out, M, N, expectedF64, absSumF64, `offset=1000 M=${M} N=${N} K=${K}`);
}

// =========================================================================
// 2d. Custom override layouts (including eff_tpc == 1)
// =========================================================================

const OVERRIDE_CONFIGS = [
  { TILE_M: 1, THREADS_PER_COL: 1, COLS_PER_WG: 4, WORKGROUP_X: 4 },
  { TILE_M: 1, COLS_PER_WG: 8, THREADS_PER_COL: 4, WORKGROUP_X: 32 },
  { TILE_M: 2, COLS_PER_WG: 4, THREADS_PER_COL: 2, WORKGROUP_X: 8 },
];

{
  const M = 5;
  const N = 17;
  const K = 513;
  const alpha = 0.375;
  const { f32, f64 } = makeActivationsF32(M, K, 6001, { padPastK: true, extraRows: 3 });
  const { words, numBlocks, expectedF64, absSumF64 } = makeQ4KWeightsAndRef(M, N, K, f64, alpha, 7001);
  for (const constants of OVERRIDE_CONFIGS) {
    const out = await runKernel({ constants, M, N, K, alpha, aF32: f32, bWords: words, numBlocks });
    assertOutputParity(out, M, N, expectedF64, absSumF64, `override=${JSON.stringify(constants)}`);
  }
}

// =========================================================================
// 2e. Raw-shader K=0, M=0, N=0 boundary tests
// =========================================================================

// K = 0 (both numBlocks = 0 and numBlocks = 1) -> zeros for 0..M*N-1, sentinel intact
for (const numBlocks of [0, 1]) {
  const out = await runKernel({
    M: 3,
    N: 9,
    K: 0,
    alpha: 1.0,
    aF32: new Float32Array(16),
    bWords: new Uint32Array(36 * 9),
    numBlocks,
  });
  for (let i = 0; i < 27; i++) {
    assert.equal(out[i], 0.0, `K=0 numBlocks=${numBlocks} idx=${i} must be 0.0`);
  }
  for (let s = 0; s < SENTINEL_COUNT; s++) {
    assert.equal(out[27 + s], SENTINEL_F32, `K=0 sentinel+${s} overwritten`);
  }
}

// M = 0 and N = 0 (both 0-workgroup and raw [1,1] workgroup dispatch) -> sentinel untouched
for (const [M, N] of [[0, 9], [3, 0]]) {
  for (const dispatchGrid of [[0, 0], [1, 1]]) {
    const out = await runKernel({
      M,
      N,
      K: 256,
      alpha: 1.0,
      aF32: new Float32Array(256),
      bWords: new Uint32Array(36 * 9),
      numBlocks: 1,
      dispatchGrid,
    });
    for (let s = 0; s < SENTINEL_COUNT; s++) {
      assert.equal(out[s], SENTINEL_F32, `M=${M} N=${N} grid=${dispatchGrid} sentinel+${s} overwritten`);
    }
  }
}

// =========================================================================
// 2f–2i. Bitwise (Uint32Array) row-invariance checks
// =========================================================================

function f32Bits(arr, count) {
  return new Uint32Array(arr.buffer, arr.byteOffset, count);
}

function makeRepeatedRowActivations(rowF32, M) {
  const K = rowF32.length;
  const out = new Float32Array(M * K);
  for (let m = 0; m < M; m++) {
    out.set(rowF32, m * K);
  }
  return out;
}

function assertAllRowsBitwiseEqualToSingleRow(outF32, refBits, M, N, label) {
  const outBits = f32Bits(outF32, M * N);
  for (let m = 0; m < M; m++) {
    const base = m * N;
    for (let c = 0; c < N; c++) {
      if (outBits[base + c] !== refBits[c]) {
        assert.fail(
          `${label} row=${m} col=${c}: bit mismatch got=0x${outBits[base + c].toString(16)} (${outF32[base + c]}) ` +
          `vs M=1 ref=0x${refBits[c].toString(16)}`
        );
      }
    }
  }
  for (let s = 0; s < SENTINEL_COUNT; s++) {
    assert.equal(outF32[M * N + s], SENTINEL_F32, `${label}: sentinel+${s} overwritten`);
  }
}

// 2f. Same row at every tile position: TILE_M=1..4, M=1..8 and 128, K=1024 (>1 chunk).
{
  const N = 32;
  const K = 1024;
  const alpha = 1.0;
  const { f32: singleRow, f64: singleRowF64 } = makeActivationsF32(1, K, 8101);
  const { words, numBlocks } = makeQ4KWeightsAndRef(1, N, K, singleRowF64, alpha, 8201);
  for (const tileM of [1, 2, 3, 4]) {
    const constants = { TILE_M: tileM };
    const refOut = await runKernel({ constants, M: 1, N, K, alpha, aF32: singleRow, bWords: words, numBlocks });
    const refBits = f32Bits(refOut, N);
    for (const M of [1, 2, 3, 4, 5, 6, 7, 8, 128]) {
      const aRep = makeRepeatedRowActivations(singleRow, M);
      const out = await runKernel({ constants, M, N, K, alpha, aF32: aRep, bWords: words, numBlocks });
      assertAllRowsBitwiseEqualToSingleRow(out, refBits, M, N, `same-row TILE_M=${tileM} M=${M} K=${K}`);
    }
  }
}

// 2g. Odd shapes: K not a multiple of 256 (both odd block count K=1029 [5 blocks] and K=1301 [6 blocks]),
//     N not a multiple of 8 (N=29), alpha !== 1 (0.375).
for (const K of [1029, 1301]) {
  const N = 29;
  const alpha = 0.375;
  const { f32: singleRow, f64: singleRowF64 } = makeActivationsF32(1, K, 8300 + K);
  const { words, numBlocks } = makeQ4KWeightsAndRef(1, N, K, singleRowF64, alpha, 8400 + K);
  for (const tileM of [2, 3, 4]) {
    const constants = { TILE_M: tileM };
    const refOut = await runKernel({ constants, M: 1, N, K, alpha, aF32: singleRow, bWords: words, numBlocks });
    const refBits = f32Bits(refOut, N);
    for (const M of [2, 3, 4, 5, 7, 8]) {
      const aRep = makeRepeatedRowActivations(singleRow, M);
      const out = await runKernel({ constants, M, N, K, alpha, aF32: aRep, bWords: words, numBlocks });
      assertAllRowsBitwiseEqualToSingleRow(out, refBits, M, N, `odd-shape TILE_M=${tileM} M=${M} N=${N} K=${K}`);
    }
  }
}

// 2h. Split check with distinct rows: whole dispatch vs split pieces starting at offsets 1, 2, and 3.
for (const { K, N, alpha } of [
  { K: 1024, N: 32, alpha: 1.0 },
  { K: 1301, N: 29, alpha: 0.375 },
]) {
  const M = 15;
  const { f32: wholeA, f64: wholeAF64 } = makeActivationsF32(M, K, 8500 + K);
  const { words, numBlocks } = makeQ4KWeightsAndRef(M, N, K, wholeAF64, alpha, 8600 + K);
  const wholeOut = await runKernel({ M, N, K, alpha, aF32: wholeA, bWords: words, numBlocks });
  const wholeBits = f32Bits(wholeOut, M * N);

  for (const pieces of [[1, 14], [2, 13], [3, 12], [1, 2, 3, 9]]) {
    let rowOffset = 0;
    for (const pieceM of pieces) {
      const pieceA = wholeA.subarray(rowOffset * K, (rowOffset + pieceM) * K);
      const pieceOut = await runKernel({ M: pieceM, N, K, alpha, aF32: pieceA, bWords: words, numBlocks });
      const pieceBits = f32Bits(pieceOut, pieceM * N);
      for (let r = 0; r < pieceM; r++) {
        for (let c = 0; c < N; c++) {
          const gotBit = pieceBits[r * N + c];
          const expBit = wholeBits[(rowOffset + r) * N + c];
          if (gotBit !== expBit) {
            assert.fail(
              `split-distinct K=${K} N=${N} pieces=${JSON.stringify(pieces)} row=${rowOffset + r} col=${c}: ` +
              `got=0x${gotBit.toString(16)} (${pieceOut[r * N + c]}) vs whole=0x${expBit.toString(16)} (${wholeOut[(rowOffset + r) * N + c]})`
            );
          }
        }
      }
      rowOffset += pieceM;
    }
    assert.equal(rowOffset, M);
  }
}

// 2i. Non-default override layouts: bitwise row-invariance on repeated rows and split distinct rows.
for (const constants of [
  { WORKGROUP_X: 16, TILE_M: 4, COLS_PER_WG: 4, THREADS_PER_COL: 4 },
  { WORKGROUP_X: 8, TILE_M: 2, COLS_PER_WG: 4, THREADS_PER_COL: 2 },
]) {
  const N = 29;
  const K = 1301;
  const alpha = 0.375;
  const { f32: singleRow, f64: singleRowF64 } = makeActivationsF32(1, K, 8701);
  const { words, numBlocks } = makeQ4KWeightsAndRef(1, N, K, singleRowF64, alpha, 8801);
  const refOut = await runKernel({ constants, M: 1, N, K, alpha, aF32: singleRow, bWords: words, numBlocks });
  const refBits = f32Bits(refOut, N);
  for (const M of [2, 3, 4, 5, 8]) {
    const aRep = makeRepeatedRowActivations(singleRow, M);
    const out = await runKernel({ constants, M, N, K, alpha, aF32: aRep, bWords: words, numBlocks });
    assertAllRowsBitwiseEqualToSingleRow(out, refBits, M, N, `override-same-row ${JSON.stringify(constants)} M=${M}`);
  }

  const M = 15;
  const { f32: wholeA, f64: wholeAF64 } = makeActivationsF32(M, K, 8901);
  const { words: splitWords, numBlocks: splitBlocks } = makeQ4KWeightsAndRef(M, N, K, wholeAF64, alpha, 9001);
  const wholeOut = await runKernel({ constants, M, N, K, alpha, aF32: wholeA, bWords: splitWords, numBlocks: splitBlocks });
  const wholeBits = f32Bits(wholeOut, M * N);
  let rowOffset = 0;
  for (const pieceM of [1, 2, 3, 9]) {
    const pieceA = wholeA.subarray(rowOffset * K, (rowOffset + pieceM) * K);
    const pieceOut = await runKernel({ constants, M: pieceM, N, K, alpha, aF32: pieceA, bWords: splitWords, numBlocks: splitBlocks });
    const pieceBits = f32Bits(pieceOut, pieceM * N);
    for (let r = 0; r < pieceM; r++) {
      for (let c = 0; c < N; c++) {
        const gotBit = pieceBits[r * N + c];
        const expBit = wholeBits[(rowOffset + r) * N + c];
        if (gotBit !== expBit) {
          assert.fail(
            `override-split ${JSON.stringify(constants)} row=${rowOffset + r} col=${c}: ` +
            `got=0x${gotBit.toString(16)} vs whole=0x${expBit.toString(16)}`
          );
        }
      }
    }
    rowOffset += pieceM;
  }
}

assert.deepEqual(gpuErrors, [], `WebGPU uncaptured errors: ${gpuErrors.join('; ')}`);

destroyDevice();
releaseNodeWebGPU();
console.log('matmul-q4k-batched-multicol-shared-gpu.test: ok');
