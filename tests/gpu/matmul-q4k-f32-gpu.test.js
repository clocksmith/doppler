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
    variant: 'q4_fused_gemv',
    kernel: 'fused_matmul_q4.wgsl',
    entry: 'main_gemv',
    previousDigest: 'sha256:02029c2254c8ddb4c2051c4322e6b11ddbcf555e27d233e7fe73277edfa0f3f7',
  },
  {
    variant: 'q4_fused_multicol',
    kernel: 'fused_matmul_q4.wgsl',
    entry: 'main_multicol',
    previousDigest: 'sha256:53d5573ae047f553dac3c226507c6e1d80a2a2a2939acb65acd8092dd229677b',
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

// Standalone decoupled moe_route_q4_f32.wgsl keeps accepting prior + current digest.
{
  const moeKey = 'moe_route_q4_f32.wgsl#main_multicol';
  const prevMoeDigest = 'sha256:22a02228b1425e2b7354b4e87c275f7b0de166925fd7cf30945d675c37aa86c8';
  const curMoeDigest = `sha256:${KERNEL_REF_CONTENT_DIGESTS[moeKey]}`;
  assert.ok(KERNEL_REF_CONTENT_DIGESTS[moeKey], `missing current digest for ${moeKey}`);
  assert.equal(
    isPublishedKernelDigest({ kernel: 'moe_route_q4_f32.wgsl', entry: 'main_multicol' }, prevMoeDigest),
    true
  );
  assert.equal(
    isPublishedKernelDigest({ kernel: 'moe_route_q4_f32.wgsl', entry: 'main_multicol' }, curMoeDigest),
    true
  );
}

// Static WGSL portability checks: pure f32, no shader-f16, no unpack4xU8.
const wgslSource = await fs.readFile(new URL('../../src/gpu/kernels/fused_matmul_q4.wgsl', import.meta.url), 'utf8');
assert.doesNotMatch(wgslSource, /\benable\s+f16\b/, 'fused_matmul_q4.wgsl must not require shader-f16');
assert.doesNotMatch(wgslSource, /\bunpack4xU8\b/, 'fused_matmul_q4.wgsl must not require unpack4xU8');
assert.match(wgslSource, /override\s+SHARED_A_MAX:\s*u32\s*=\s*3584u;/, 'fused_matmul_q4.wgsl must retain SHARED_A_MAX override');

// =========================================================================
// 2. Physical WebGPU parity & contract tests
// =========================================================================

const requireGpu = process.argv.includes('--require-gpu');
const { probeNodeGPU } = await import('../helpers/gpu-probe.js');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`matmul-q4k-f32-gpu.test: skipped (${probe.reason})`);
  process.exit(0);
}

const { getDevice, getKernelCapabilities, destroyDevice } = await import('../../src/gpu/device.js');
const { readBuffer } = await import('../../src/memory/buffer-pool.js');
const { releaseNodeWebGPU } = await import('../../src/tooling/node-webgpu.js');

const caps = getKernelCapabilities();
if (!caps?.hasSubgroups) {
  assert(!requireGpu, `subgroups required (hasSubgroups=${Boolean(caps?.hasSubgroups)})`);
  console.log(`matmul-q4k-f32-gpu.test: skipped (hasSubgroups=${Boolean(caps?.hasSubgroups)})`);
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
const SENTINEL_F32 = -98765.25;
const SENTINEL_COUNT = 32;

const f32ViewBuf = new ArrayBuffer(4);
const f32View = new Float32Array(f32ViewBuf);
const i32View = new Int32Array(f32ViewBuf);
function toOrderedF32(value) {
  f32View[0] = value;
  const bits = i32View[0];
  return bits < 0 ? -(bits & 0x7fffffff) : bits;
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
  const total = Math.max(4, N + SENTINEL_COUNT);
  const arr = new Float32Array(total);
  arr.fill(Number.NaN, 0, N);
  arr.fill(SENTINEL_F32, N, N + SENTINEL_COUNT);
  return { buf: makeBuf(arr, owned), totalElements: total };
}

function makeActivationsF32(K, seed, commonOffset = 0.0) {
  const paddedK = Math.max(4, Math.ceil(K / QK_K) * QK_K);
  const f32 = new Float32Array(paddedK);
  const f64 = new Float64Array(K);
  let s = (seed * 2246822519 + 3266489917) >>> 0;
  for (let k = 0; k < K; k++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    const raw = commonOffset + (((s >>> 16) / 65535) - 0.5) * 0.6;
    f32[k] = raw;
    f64[k] = f32[k];
  }
  // Fill past-K padding up to the next 256-element boundary with a large nonzero
  // sentinel so any out-of-bounds tail read past u.K fails loudly.
  f32.fill(1000.0, K, paddedK);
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

const shaderModule = device.createShaderModule({ code: wgslSource, label: 'fused_matmul_q4.wgsl' });
const pipelineCache = new Map();
function getPipeline(entry, constants) {
  const key = `${entry}:${JSON.stringify(constants)}`;
  let pipeline = pipelineCache.get(key);
  if (!pipeline) {
    pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: shaderModule,
        entryPoint: entry,
        constants,
      },
    });
    pipelineCache.set(key, pipeline);
  }
  return pipeline;
}

async function runKernel({ entry, constants, N, K, alpha, aF32, bWords, numBlocks, dispatchWgs }) {
  const owned = [];
  try {
    const pipeline = getPipeline(entry, constants);
    const uBuf = makeUniform(1, N, K, alpha, numBlocks, owned);
    const aBuf = makeBuf(aF32, owned);
    const bBuf = makeBuf(bWords, owned);
    const { buf: cBuf, totalElements } = makeSentinelOut(N, owned);

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: aBuf } },
        { binding: 2, resource: { buffer: bBuf } },
        { binding: 3, resource: { buffer: cBuf } },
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
    const raw = await readBuffer(cBuf, totalElements * 4);
    return new Float32Array(raw);
  } finally {
    for (const buf of owned) buf.destroy();
  }
}

function assertOutputParity(outF32, N, expectedF64, absSumF64, label) {
  for (let i = 0; i < N; i++) {
    const got = outF32[i];
    assert.ok(Number.isFinite(got), `${label} col=${i}: non-finite output ${got}`);
    const exp = Math.fround(expectedF64[i]);
    const ulpDiff = Math.abs(toOrderedF32(got) - toOrderedF32(exp));
    const absDiff = Math.abs(got - expectedF64[i]);
    const relTol = Math.max(1e-5, Math.abs(expectedF64[i]) * 1e-5, absSumF64[i] * 5e-6);
    assert.ok(
      ulpDiff <= 8 || absDiff <= relTol,
      `${label} col=${i}: got=${got}, exp=${expectedF64[i]}, ulpDiff=${ulpDiff}, absDiff=${absDiff}, relTol=${relTol}`
    );
  }
  for (let s = 0; s < SENTINEL_COUNT; s++) {
    assert.equal(
      outF32[N + s],
      SENTINEL_F32,
      `${label}: sentinel at N+${s} overwritten (${outF32[N + s]})`
    );
  }
}

// =========================================================================
// 2a. Shape matrix: K = 129..15360 and N = 1, 33, 65, 1027
// =========================================================================

const SHAPE_CASES = [
  { N: 33, K: 129, alpha: 1.0 },
  { N: 1, K: 256, alpha: 0.375 },
  { N: 33, K: 512, alpha: 1.0 },
  { N: 65, K: 1301, alpha: 0.375 },
  { N: 33, K: 2048, alpha: 1.0 },
  { N: 65, K: 2049, alpha: 0.375 },
  { N: 33, K: 2304, alpha: 1.0 },
  { N: 1, K: 4096, alpha: 0.375 },
  { N: 33, K: 4352, alpha: 1.0 },
  { N: 1027, K: 6144, alpha: 0.375 },
  { N: 33, K: 15360, alpha: 1.0 },
];

for (let idx = 0; idx < SHAPE_CASES.length; idx++) {
  const { N, K, alpha } = SHAPE_CASES[idx];
  const { f32, f64 } = makeActivationsF32(K, idx + 101);
  const { words, numBlocks, expectedF64, absSumF64 } = makeQ4KWeightsAndRef(N, K, f64, alpha, idx + 501);
  for (const spec of ENTRY_SPECS) {
    const out = await runKernel({
      entry: spec.entry,
      constants: {},
      N,
      K,
      alpha,
      aF32: f32,
      bWords: words,
      numBlocks,
    });
    assertOutputParity(out, N, expectedF64, absSumF64, `${spec.entry} N=${N} K=${K} alpha=${alpha}`);
  }
}

// =========================================================================
// 2b. Large common-offset activation test (no catastrophic cancellation)
// =========================================================================

for (const K of [2048, 5120, 15360]) {
  const N = 33;
  const alpha = 1.0;
  const { f32, f64 } = makeActivationsF32(K, 3000 + K, 1000.0);
  const { words, numBlocks, expectedF64, absSumF64 } = makeQ4KWeightsAndRef(N, K, f64, alpha, 4000 + K);
  for (const spec of ENTRY_SPECS) {
    const out = await runKernel({
      entry: spec.entry,
      constants: {},
      N,
      K,
      alpha,
      aF32: f32,
      bWords: words,
      numBlocks,
    });
    assertOutputParity(out, N, expectedF64, absSumF64, `${spec.entry} offset=1000 K=${K}`);
  }
}

// =========================================================================
// 2c. Constant override matrix: 32x8, 64x4, 16x16, 256x1, SHARED_A_MAX=1
// =========================================================================

const OVERRIDE_CONFIGS = [
  { COLS_PER_WG: 32, THREADS_PER_COL_GEMV: 8 },
  { COLS_PER_WG: 64, THREADS_PER_COL_GEMV: 4 },
  { COLS_PER_WG: 16, THREADS_PER_COL_GEMV: 16 },
  { COLS_PER_WG: 256, THREADS_PER_COL_GEMV: 1 },
  { COLS_PER_WG: 64, THREADS_PER_COL_GEMV: 4, SHARED_A_MAX: 1 },
];

{
  const N = 65;
  const K = 2049;
  const alpha = 0.375;
  const { f32, f64 } = makeActivationsF32(K, 777);
  const { words, numBlocks, expectedF64, absSumF64 } = makeQ4KWeightsAndRef(N, K, f64, alpha, 1777);

  for (const spec of ENTRY_SPECS) {
    for (const constants of OVERRIDE_CONFIGS) {
      const out = await runKernel({
        entry: spec.entry,
        constants,
        N,
        K,
        alpha,
        aF32: f32,
        bWords: words,
        numBlocks,
      });
      assertOutputParity(
        out,
        N,
        expectedF64,
        absSumF64,
        `${spec.entry} overrides=${JSON.stringify(constants)}`
      );
    }
  }
}

// =========================================================================
// 2d. USE_FULL_BLOCK_FAST_PATH = 1 (K multiple of 256)
// =========================================================================

for (const K of [256, 2048, 2304, 6144]) {
  const N = 65;
  const alpha = 0.375;
  const { f32, f64 } = makeActivationsF32(K, 8000 + K);
  const { words, numBlocks, expectedF64, absSumF64 } = makeQ4KWeightsAndRef(N, K, f64, alpha, 9000 + K);
  for (const spec of ENTRY_SPECS) {
    const out = await runKernel({
      entry: spec.entry,
      constants: { COLS_PER_WG: 64, THREADS_PER_COL_GEMV: 4, USE_FULL_BLOCK_FAST_PATH: 1 },
      N,
      K,
      alpha,
      aF32: f32,
      bWords: words,
      numBlocks,
    });
    assertOutputParity(out, N, expectedF64, absSumF64, `${spec.entry} fastpath K=${K}`);
  }
}

// =========================================================================
// 2e. Raw-shader K=0 and N=0 boundary tests
// =========================================================================

for (const spec of ENTRY_SPECS) {
  for (const numBlocks of [0, 1]) {
    const out = await runKernel({
      entry: spec.entry,
      constants: {},
      N: 33,
      K: 0,
      alpha: 1.0,
      aF32: new Float32Array(8),
      bWords: new Uint32Array(36 * 33),
      numBlocks,
    });
    for (let i = 0; i < 33; i++) {
      assert.equal(out[i], 0.0, `${spec.entry} K=0 numBlocks=${numBlocks} col=${i} must be 0.0`);
    }
    for (let s = 0; s < SENTINEL_COUNT; s++) {
      assert.equal(out[33 + s], SENTINEL_F32, `${spec.entry} K=0 sentinel+${s} overwritten`);
    }
  }

  for (const dispatchWgs of [0, 1]) {
    const out = await runKernel({
      entry: spec.entry,
      constants: {},
      N: 0,
      K: 256,
      alpha: 1.0,
      aF32: new Float32Array(256),
      bWords: new Uint32Array(36),
      numBlocks: 1,
      dispatchWgs,
    });
    for (let s = 0; s < SENTINEL_COUNT; s++) {
      assert.equal(out[s], SENTINEL_F32, `${spec.entry} N=0 wg=${dispatchWgs} sentinel+${s} overwritten`);
    }
  }
}

assert.deepEqual(gpuErrors, [], `WebGPU uncaptured errors: ${gpuErrors.join('; ')}`);

destroyDevice();
releaseNodeWebGPU();
console.log('matmul-q4k-f32-gpu.test: ok');
