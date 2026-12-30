import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { isPublishedKernelDigest } from '../helpers/published-kernel-digests.js';
import { KERNEL_REF_CONTENT_DIGESTS } from '../../src/config/kernels/kernel-ref-digests.js';
import { getMatmulConfig } from '../../src/gpu/kernels/matmul-selection.js';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';

// =========================================================================
// 1. CPU-only contract checks (always run, even without GPU)
// =========================================================================

const ENTRY_SPECS = [
  {
    variant: 'q4_fused_multicol_f16a',
    kernel: 'fused_matmul_q4_multicol_f16a.wgsl',
    entry: 'main_multicol_f16a',
    previousDigest: 'sha256:bde56c42f6e8a6b4bf5ceaf32b117c6a48c5341801976e049cd48b5f5a768e13',
  },
  {
    variant: 'q4_fused_multicol_f16a_f32acc',
    kernel: 'fused_matmul_q4_multicol_f16a_f32acc.wgsl',
    entry: 'main_multicol_f16a_f32acc',
    previousDigest: 'sha256:6fa72c1d1d1091e5318161df337474ae2a87042a7e51103fcadef418f57659a9',
  },
];

for (const spec of ENTRY_SPECS) {
  const refKey = `${spec.kernel}#${spec.entry}`;
  const currentDigest = `sha256:${KERNEL_REF_CONTENT_DIGESTS[refKey]}`;
  assert.ok(KERNEL_REF_CONTENT_DIGESTS[refKey], `missing current digest for ${refKey}`);
  assert.notEqual(currentDigest, spec.previousDigest, `${refKey} digest should have rotated`);
  assert.equal(
    isPublishedKernelDigest({ kernel: spec.kernel, entry: spec.entry }, spec.previousDigest),
    true,
    `${refKey} must keep accepting previous published digest`
  );
  assert.equal(
    isPublishedKernelDigest({ kernel: spec.kernel, entry: spec.entry }, currentDigest),
    true,
    `${refKey} must accept current published digest`
  );

  // JS constant validation contract
  assert.deepEqual(
    getMatmulConfig(spec.variant, { COLS_PER_WG: 64, THREADS_PER_COL_GEMV: 4 }).workgroupSize,
    [256, 1, 1]
  );
  assert.throws(
    () => getMatmulConfig(spec.variant, { COLS_PER_WG: 64, THREADS_PER_COL_GEMV: 8 }),
    /COLS_PER_WG \* THREADS_PER_COL_GEMV === WORKGROUP_SIZE/
  );
  assert.throws(
    () => getMatmulConfig(spec.variant, { WORKGROUP_SIZE: 512, COLS_PER_WG: 64, THREADS_PER_COL_GEMV: 8 }),
    /WORKGROUP_SIZE <= 256/
  );
}

// =========================================================================
// 2. Physical WebGPU parity & contract tests
// =========================================================================

const requireGpu = process.argv.includes('--require-gpu');
const { probeNodeGPU } = await import('../helpers/gpu-probe.js');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`matmul-q4k-multicol-f16a-gpu.test: skipped (${probe.reason})`);
  process.exit(0);
}

const { getDevice, getKernelCapabilities, destroyDevice } = await import('../../src/gpu/device.js');
const { readBuffer } = await import('../../src/memory/buffer-pool.js');
const { releaseNodeWebGPU } = await import('../../src/tooling/node-webgpu.js');

const caps = getKernelCapabilities();
if (!caps?.hasF16 || !caps?.hasSubgroups) {
  assert(!requireGpu, `shader-f16 and subgroups required (hasF16=${Boolean(caps?.hasF16)}, hasSubgroups=${Boolean(caps?.hasSubgroups)})`);
  console.log(
    `matmul-q4k-multicol-f16a-gpu.test: skipped (hasF16=${Boolean(caps?.hasF16)}, hasSubgroups=${Boolean(caps?.hasSubgroups)})`
  );
  destroyDevice();
  releaseNodeWebGPU();
  process.exit(0);
}

const device = getDevice();
const gpuErrors = [];
device.addEventListener('uncapturederror', (event) => gpuErrors.push(event.error.message));

const QK_K = 256;
const BLOCK_U32S = 36;
const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
const SENTINEL_F16_BITS = float32ToFloat16(-321.5);
const SENTINEL_COUNT = 32;

function toOrderedF16(bits) {
  return (bits & 0x8000) ? -(bits & 0x7fff) : (bits & 0x7fff);
}

function makeBuf(data, owned, usage = STORAGE) {
  const byteLen = Math.max(16, Math.ceil(data.byteLength / 4) * 4);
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

function makeSentinelOut(N, owned) {
  const total = Math.ceil((N + SENTINEL_COUNT) / 2) * 2;
  const arr = new Uint16Array(Math.max(8, total));
  arr.fill(0x7e00, 0, N);
  arr.fill(SENTINEL_F16_BITS, N, N + SENTINEL_COUNT);
  return { buf: makeBuf(arr, owned), totalElements: arr.length };
}

function makeActivationsF16(K, seed) {
  const paddedK = Math.max(4, Math.ceil(K / QK_K) * QK_K);
  const f16Bits = new Uint16Array(paddedK);
  const f64Vals = new Float64Array(K);
  let s = (seed * 2246822519 + 3266489917) >>> 0;
  for (let k = 0; k < K; k++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    const raw = (((s >>> 16) / 65535) - 0.5) * 0.6;
    const bits = float32ToFloat16(raw);
    f16Bits[k] = bits;
    f64Vals[k] = float16ToFloat32(bits);
  }
  // Fill past-K padding up to the next 256-element boundary with a large nonzero
  // sentinel so any out-of-bounds tail read past u.K fails loudly.
  const padSentinel = float32ToFloat16(1000.0);
  f16Bits.fill(padSentinel, K, paddedK);
  return { f16Bits, f64Vals };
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

function makeQ4KWeightsAndRef(N, K, aF64, alpha, seed) {
  const numBlocks = Math.ceil(K / QK_K);
  const words = new Uint32Array(Math.max(36, N * numBlocks * BLOCK_U32S));
  const expectedF64 = new Float64Array(N);
  const absSumF64 = new Float64Array(N);
  let s = (seed * 2654435761 + 17) >>> 0;
  const nextByte = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s >>> 24) & 0xff;
  };
  const scaleBytes = new Uint8Array(12);

  for (let col = 0; col < N; col++) {
    let colSum = 0.0;
    let colAbs = 0.0;
    for (let b = 0; b < numBlocks; b++) {
      const base = (col * numBlocks + b) * BLOCK_U32S;
      // Vary sign & magnitude of d and dmin, including high bits in scaleBytes[0..7] for j>=4.
      const dSign = ((col + b) & 1) === 0 ? 1.0 : -1.0;
      const dHalf = float32ToFloat16(dSign * (0.004 + (nextByte() / 255) * 0.02));
      const dminHalf = float32ToFloat16(0.002 + (nextByte() / 255) * 0.015);
      words[base] = (dHalf & 0xffff) | ((dminHalf & 0xffff) << 16);
      const d = float16ToFloat32(dHalf);
      const dmin = float16ToFloat32(dminHalf);

      for (let i = 0; i < 12; i++) {
        scaleBytes[i] = nextByte();
      }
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
            if (kEven < K) {
              const prod = aF64[kEven] * (sEven * qLo - mEven);
              colSum += prod;
              colAbs += Math.abs(prod);
            }
            const kOdd = pairK + 32 + uIdx * 4 + lane;
            if (kOdd < K) {
              const prod = aF64[kOdd] * (sOdd * qHi - mOdd);
              colSum += prod;
              colAbs += Math.abs(prod);
            }
          }
        }
      }
    }
    expectedF64[col] = colSum * alpha;
    absSumF64[col] = colAbs * Math.abs(alpha);
  }
  return { words, numBlocks, expectedF64, absSumF64 };
}

const shaderModules = new Map();
for (const spec of ENTRY_SPECS) {
  const code = await fs.readFile(new URL(`../../src/gpu/kernels/${spec.kernel}`, import.meta.url), 'utf8');
  shaderModules.set(spec.entry, device.createShaderModule({ code, label: spec.kernel }));
}

const pipelineCache = new Map();
function getPipeline(entry, constants) {
  const key = `${entry}:${JSON.stringify(constants)}`;
  let pipeline = pipelineCache.get(key);
  if (!pipeline) {
    pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: shaderModules.get(entry),
        entryPoint: entry,
        constants,
      },
    });
    pipelineCache.set(key, pipeline);
  }
  return pipeline;
}

async function runKernel({ entry, constants, N, K, alpha, aF16Bits, bWords, numBlocks, dispatchWgs }) {
  const owned = [];
  try {
    const pipeline = getPipeline(entry, constants);
    const uBuf = makeUniform(1, N, K, alpha, numBlocks, owned);
    const aBuf = makeBuf(aF16Bits, owned);
    const bBuf = makeBuf(bWords, owned);
    const { buf: cBuf, totalElements } = makeSentinelOut(N, owned);

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: aBuf } },
        { binding: 2, resource: { buffer: bBuf } },
        { binding: 4, resource: { buffer: cBuf } },
      ],
    });

    const colsPerWg = constants.COLS_PER_WG ?? 32;
    const wgCount = dispatchWgs ?? Math.ceil(N / colsPerWg);
    const encoder = device.createCommandEncoder();
    if (wgCount > 0) {
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(wgCount, 1, 1);
      pass.end();
    }
    device.queue.submit([encoder.finish()]);
    const raw = await readBuffer(cBuf, totalElements * 2);
    return new Uint16Array(raw);
  } finally {
    for (const buf of owned) buf.destroy();
  }
}

function assertOutputParity(outBits, N, expectedF64, absSumF64, label) {
  for (let i = 0; i < N; i++) {
    const gotBits = outBits[i];
    const got = float16ToFloat32(gotBits);
    assert.ok(Number.isFinite(got), `${label} col=${i}: non-finite output 0x${gotBits.toString(16)}`);
    const expBits = float32ToFloat16(expectedF64[i]);
    const exp = float16ToFloat32(expBits);
    const ulpDiff = Math.abs(toOrderedF16(gotBits) - toOrderedF16(expBits));
    const cancelTol = Math.max(2e-4, absSumF64[i] * 2e-5);
    assert.ok(
      ulpDiff <= 2 || Math.abs(got - exp) <= cancelTol,
      `${label} col=${i}: got=${got} (0x${gotBits.toString(16)}), exp=${exp} (0x${expBits.toString(16)}), `
      + `ulpDiff=${ulpDiff}, absDiff=${Math.abs(got - exp)}, cancelTol=${cancelTol}`
    );
  }
  for (let s = 0; s < SENTINEL_COUNT; s++) {
    assert.equal(
      outBits[N + s],
      SENTINEL_F16_BITS,
      `${label}: sentinel at N+${s} overwritten (0x${outBits[N + s].toString(16)})`
    );
  }
}

// =========================================================================
// 2a. Shape matrix: all required K values (129..15360) and N values (1, 33, 65, 1027)
// =========================================================================

const SHAPE_CASES = [
  { N: 33, K: 129, alpha: 1.0 },
  { N: 1, K: 256, alpha: 0.375 },
  { N: 33, K: 512, alpha: 1.0 },
  { N: 65, K: 1301, alpha: 0.375 },
  { N: 33, K: 4096, alpha: 1.0 },
  { N: 65, K: 4097, alpha: 0.375 },
  { N: 33, K: 4352, alpha: 1.0 },
  { N: 1, K: 8192, alpha: 0.375 },
  { N: 33, K: 8449, alpha: 1.0 },
  { N: 1027, K: 4097, alpha: 0.375 },
  { N: 33, K: 15360, alpha: 1.0 },
];

for (let idx = 0; idx < SHAPE_CASES.length; idx++) {
  const { N, K, alpha } = SHAPE_CASES[idx];
  const { f16Bits, f64Vals } = makeActivationsF16(K, idx + 101);
  const { words, numBlocks, expectedF64, absSumF64 } = makeQ4KWeightsAndRef(N, K, f64Vals, alpha, idx + 501);
  for (const spec of ENTRY_SPECS) {
    const outBits = await runKernel({
      entry: spec.entry,
      constants: {},
      N,
      K,
      alpha,
      aF16Bits: f16Bits,
      bWords: words,
      numBlocks,
    });
    assertOutputParity(outBits, N, expectedF64, absSumF64, `${spec.entry} N=${N} K=${K} alpha=${alpha}`);
  }
}

// =========================================================================
// 2b. Constant override matrix: 32x8, 64x4, 16x16, 256x1 x FORCE_SHARED_REDUCE {0, 1}
// =========================================================================

const OVERRIDE_CONFIGS = [
  { COLS_PER_WG: 32, THREADS_PER_COL_GEMV: 8 },
  { COLS_PER_WG: 64, THREADS_PER_COL_GEMV: 4 },
  { COLS_PER_WG: 16, THREADS_PER_COL_GEMV: 16 },
  { COLS_PER_WG: 256, THREADS_PER_COL_GEMV: 1 },
];

{
  const N = 65;
  const K = 4097;
  const alpha = 0.375;
  const { f16Bits, f64Vals } = makeActivationsF16(K, 999);
  const { words, numBlocks, expectedF64, absSumF64 } = makeQ4KWeightsAndRef(N, K, f64Vals, alpha, 1999);

  for (const spec of ENTRY_SPECS) {
    for (const tile of OVERRIDE_CONFIGS) {
      for (const forceShared of [0, 1]) {
        const constants = { ...tile, FORCE_SHARED_REDUCE: forceShared };
        const outBits = await runKernel({
          entry: spec.entry,
          constants,
          N,
          K,
          alpha,
          aF16Bits: f16Bits,
          bWords: words,
          numBlocks,
        });
        assertOutputParity(
          outBits,
          N,
          expectedF64,
          absSumF64,
          `${spec.entry} ${tile.COLS_PER_WG}x${tile.THREADS_PER_COL_GEMV} shared=${forceShared}`
        );
      }
    }
  }
}

// =========================================================================
// 2c. Raw-shader K=0 and N=0 boundary tests
// =========================================================================

for (const spec of ENTRY_SPECS) {
  // K = 0 with N = 33 (both numBlocks = 0 and numBlocks = 1) -> exact zeros for 0..32, sentinel intact
  for (const numBlocks of [0, 1]) {
    const outBits = await runKernel({
      entry: spec.entry,
      constants: {},
      N: 33,
      K: 0,
      alpha: 1.0,
      aF16Bits: new Uint16Array(8),
      bWords: new Uint32Array(36 * 33),
      numBlocks,
    });
    for (let i = 0; i < 33; i++) {
      assert.equal(outBits[i], 0x0000, `${spec.entry} K=0 numBlocks=${numBlocks} col=${i} must be 0.0`);
    }
    for (let s = 0; s < SENTINEL_COUNT; s++) {
      assert.equal(outBits[33 + s], SENTINEL_F16_BITS, `${spec.entry} K=0 sentinel+${s} overwritten`);
    }
  }

  // N = 0 with 0 dispatches AND raw 1-workgroup dispatch -> sentinel completely untouched
  for (const dispatchWgs of [0, 1]) {
    const outBits = await runKernel({
      entry: spec.entry,
      constants: {},
      N: 0,
      K: 256,
      alpha: 1.0,
      aF16Bits: new Uint16Array(256),
      bWords: new Uint32Array(36),
      numBlocks: 1,
      dispatchWgs,
    });
    for (let s = 0; s < SENTINEL_COUNT; s++) {
      assert.equal(outBits[s], SENTINEL_F16_BITS, `${spec.entry} N=0 wg=${dispatchWgs} sentinel+${s} overwritten`);
    }
  }
}

// =========================================================================
// 2d. Deterministic Mode-1 proof (subgroupShuffleXor vs sequential shared reduction)
// =========================================================================
// Craft 8 blocks (K = 2048, THREADS_PER_COL_GEMV = 8):
//   block 0 (tid 0): +2^24 (+16777216.0)
//   block 1 (tid 1): -2^24 (-16777216.0)
//   block 4 (tid 4): +0.5
//   block 5 (tid 5): +0.5
//   blocks 2, 3, 6, 7: 0.0
// Mode 1 (subgroupShuffleXor offset 4 -> 2 -> 1):
//   fl(+2^24 + 0.5) = +2^24, fl(-2^24 + 0.5) = -2^24 -> (+2^24) + (-2^24) = 0.0!
// Mode 0 (FORCE_SHARED_REDUCE = 1, sequential left-to-right 0..7):
//   (+2^24 + -2^24) + 0.5 + 0.5 = 1.0!

{
  const N = 4;
  const K = 2048;
  const numBlocks = 8;
  const aF16Bits = new Uint16Array(K);
  const f16_1024 = float32ToFloat16(1024.0);
  const f16_1 = float32ToFloat16(1.0);
  aF16Bits.fill(f16_1024, 0, 512);      // blocks 0, 1
  aF16Bits.fill(f16_1, 1024, 1536);     // blocks 4, 5

  const words = new Uint32Array(N * numBlocks * BLOCK_U32S);
  const setUniformBlock = (col, b, dFloat) => {
    const base = (col * numBlocks + b) * BLOCK_U32S;
    const dHalf = float32ToFloat16(dFloat);
    const dminHalf = float32ToFloat16(0.0);
    words[base] = (dHalf & 0xffff) | ((dminHalf & 0xffff) << 16);
    // All 8 sub-block scales = 1, mins = 0:
    // j=0..3 -> scaleBytes[0..3]=1, scaleBytes[4..7]=0
    // j=4..7 -> scaleBytes[8..11]=0x01 (low nibble=1 -> sc=1, high nibble=0 -> mn=0)
    words[base + 1] = 0x01010101;
    words[base + 2] = 0x00000000;
    words[base + 3] = 0x01010101;
    // All nibbles q = 1 (byte 0x11 -> low nibble 1, high nibble 1)
    for (let i = 0; i < 32; i++) {
      words[base + 4 + i] = 0x11111111;
    }
  };

  for (let col = 0; col < N; col++) {
    setUniformBlock(col, 0, 64.0);     // 256 * 1024 * 64 = +2^24
    setUniformBlock(col, 1, -64.0);    // 256 * 1024 * -64 = -2^24
    setUniformBlock(col, 4, 1 / 512);  // 256 * 1 * (1/512) = +0.5
    setUniformBlock(col, 5, 1 / 512);  // 256 * 1 * (1/512) = +0.5
  }

  const subgroupMinSize = device.adapterInfo?.subgroupMinSize ?? caps?.subgroupMinSize ?? 8;

  for (const spec of ENTRY_SPECS) {
    const sharedOut = await runKernel({
      entry: spec.entry,
      constants: { COLS_PER_WG: 32, THREADS_PER_COL_GEMV: 8, FORCE_SHARED_REDUCE: 1 },
      N,
      K,
      alpha: 1.0,
      aF16Bits,
      bWords: words,
      numBlocks,
    });
    for (let col = 0; col < N; col++) {
      assert.equal(
        float16ToFloat32(sharedOut[col]),
        1.0,
        `${spec.entry} FORCE_SHARED_REDUCE=1 col=${col} expected sequential 1.0, got ${float16ToFloat32(sharedOut[col])}`
      );
    }

    const subgroupOut = await runKernel({
      entry: spec.entry,
      constants: { COLS_PER_WG: 32, THREADS_PER_COL_GEMV: 8, FORCE_SHARED_REDUCE: 0 },
      N,
      K,
      alpha: 1.0,
      aF16Bits,
      bWords: words,
      numBlocks,
    });
    for (let col = 0; col < N; col++) {
      const val = float16ToFloat32(subgroupOut[col]);
      if (subgroupMinSize >= 8) {
        assert.equal(
          val,
          0.0,
          `${spec.entry} FORCE_SHARED_REDUCE=0 col=${col} must execute mode-1 subgroupShuffleXor (expected 0.0, got ${val})`
        );
      } else {
        assert.ok(val === 0.0 || val === 1.0, `${spec.entry} unexpected reduction value ${val}`);
      }
    }
  }
}

assert.deepEqual(gpuErrors, [], `WebGPU uncaptured errors: ${gpuErrors.join('; ')}`);

destroyDevice();
releaseNodeWebGPU();
console.log('matmul-q4k-multicol-f16a-gpu.test: ok');
