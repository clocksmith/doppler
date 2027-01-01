import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { destroyDevice, getDevice } from '../../src/gpu/device.js';
import { CommandRecorder } from '../../src/gpu/command-recorder.js';
import { createTensor } from '../../src/gpu/tensor.js';
import { createWeightBuffer } from '../../src/gpu/weight-buffer.js';
import {
  destroyBufferPool,
  getBufferPool,
  readBuffer,
  releaseBuffer,
} from '../../src/memory/buffer-pool.js';
import { resetUniformCache } from '../../src/gpu/uniform-cache.js';
import { clearPipelineCaches } from '../../src/gpu/kernels/pipeline-cache.js';
import { clearShaderCaches } from '../../src/gpu/kernels/shader-cache.js';
import {
  runFusedGateUpGelu,
  recordFusedGateUpGelu,
} from '../../src/gpu/kernels/fused-gate-up-gelu.js';
import { runMatmul } from '../../src/gpu/kernels/matmul.js';
import { runGeLU } from '../../src/gpu/kernels/gelu.js';
import { float32ToFloat16 } from './reference/dequant.js';
import { f16ToF32 } from '../../src/loader/dtype-utils.js';

// Pre-registered numerical tolerances (fixed before any physical GPU run):
//
// 1) Primary authority: fused GPU f16 output vs independent JS f64 reference
//    implementing `gelu_tanh(gate) * up` from the exact f16->f32 quantized
//    input and weight buffers.
//    - `fused_gate_up_gelu_gated_f16.wgsl` accumulates dot products and
//      evaluates `gelu_tanh(gate) * up` in f32, then casts once to f16.
//    - IEEE-754 f16 has 10 mantissa bits (eps = 2^-10 ~= 9.77e-4; round-to-
//      nearest error <= 0.5 ULP, plus up to ~1-1.5 ULP where f32 summation
//      order or GPU tanh crosses an f16 midpoint).
//    - Bound: |gpu - ref| <= 2e-4 + 2e-3 * |ref| (~2 f16 ULPs + near-zero floor).
const REF_ABS_TOL = 2e-4;
const REF_REL_TOL = 2e-3;

// 2) Secondary comparison: fused GPU f16 output vs unfused Doppler GPU f16 path
//    (`runMatmul` gate f16 + `runMatmul` up f16 + `runGeLU` f16 with gate).
//    - Unlike the fused kernel's f32 inner arithmetic, `gelu_f16.wgsl` rounds
//      intermediate gate/up activations to f16 and evaluates `x^3` and `tanh`
//      in f16 arithmetic, introducing additional intermediate f16 rounding error.
//    - Bound: |fused - unfused| <= 2e-3 + 1e-2 * |unfused|.
const UNFUSED_ABS_TOL = 2e-3;
const UNFUSED_REL_TOL = 1e-2;

// Exact GELU form from src/gpu/kernels/fused_gate_up_gelu_gated_f16.wgsl:52-58 (`gelu_tanh`).
const GELU_FORM = 'gelu_tanh';
function geluTanhRef(x) {
  const c = 0.7978845608;
  const k = 0.044715;
  const inner = Math.max(-15.0, Math.min(15.0, c * (x + k * x * x * x)));
  return 0.5 * x * (1.0 + Math.tanh(inner));
}

function makePrng(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function quantizeF16Array(length, scale, rng) {
  const bits = new Uint16Array(length);
  const f32 = new Float32Array(length);
  for (let i = 0; i < length; i += 1) {
    const val = (rng() - 0.5) * 2 * scale;
    const h = float32ToFloat16(val);
    bits[i] = h;
    f32[i] = f16ToF32(h);
  }
  return { bits, f32 };
}

function computeCpuReference(inputF32, gateF32, upF32, M, K, N, transposeB) {
  const expected = new Float64Array(M * N);
  for (let m = 0; m < M; m += 1) {
    const aBase = m * K;
    const outBase = m * N;
    if (transposeB) {
      for (let n = 0; n < N; n += 1) {
        const wBase = n * K;
        let gateSum = 0;
        let upSum = 0;
        for (let k = 0; k < K; k += 1) {
          const a = inputF32[aBase + k];
          gateSum += a * gateF32[wBase + k];
          upSum += a * upF32[wBase + k];
        }
        expected[outBase + n] = geluTanhRef(gateSum) * upSum;
      }
    } else {
      for (let n = 0; n < N; n += 1) {
        let gateSum = 0;
        let upSum = 0;
        for (let k = 0; k < K; k += 1) {
          const a = inputF32[aBase + k];
          const wIdx = k * N + n;
          gateSum += a * gateF32[wIdx];
          upSum += a * upF32[wIdx];
        }
        expected[outBase + n] = geluTanhRef(gateSum) * upSum;
      }
    }
  }
  return expected;
}

async function readF16Bits(buffer, elementCount) {
  const alignedBytes = Math.ceil((elementCount * 2) / 4) * 4;
  const raw = await readBuffer(buffer, alignedBytes);
  return new Uint16Array(raw, 0, elementCount);
}

function compareF16Bits(actualBits, referenceValues, absTol, relTol, label) {
  assert.equal(actualBits.length, referenceValues.length, `${label}: element count mismatch`);
  let maxAbsError = 0;
  let maxRelError = 0;
  let worstIndex = -1;
  for (let i = 0; i < actualBits.length; i += 1) {
    const actual = f16ToF32(actualBits[i]);
    const ref = referenceValues[i];
    const absErr = Math.abs(actual - ref);
    const relErr = absErr / Math.max(Math.abs(ref), 1e-6);
    if (absErr > maxAbsError) {
      maxAbsError = absErr;
      worstIndex = i;
    }
    if (relErr > maxRelError) {
      maxRelError = relErr;
    }
    const allowed = absTol + relTol * Math.abs(ref);
    assert(
      Number.isFinite(actual) && absErr <= allowed,
      `${label} idx=${i}: actual=${actual} ref=${ref} absErr=${absErr} allowed=${allowed}`
    );
  }
  return { maxAbsError, maxRelError, worstIndex };
}

const requireGpu = process.argv.includes('--require-gpu');
const shaderUrl = new URL('../../src/gpu/kernels/fused_gate_up_gelu_gated_f16.wgsl', import.meta.url);
const shaderSource = await readFile(shaderUrl, 'utf8');
const shaderSha256 = createHash('sha256').update(shaderSource).digest('hex');

const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, `GPU required (--require-gpu): ${probe.reason}`);
  console.log(`fused-gate-up-gelu-parity.test: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
if (!device.features?.has?.('shader-f16')) {
  destroyDevice();
  assert(!requireGpu, 'GPU required (--require-gpu): device lacks shader-f16');
  console.log('fused-gate-up-gelu-parity.test: skipped (shader-f16 unavailable)');
  process.exit(0);
}

const uncapturedErrors = [];
device.addEventListener?.('uncapturederror', (event) => {
  uncapturedErrors.push(event?.error?.message ?? String(event));
});

// Shapes: neutral non-tile-multiple edge cases plus the FFN dimensions
// (hiddenSize=1536, intermediateSize=6144) declared in
// models/local/gemma-4-e2b-it-q4k-ehf16-af32/manifest.json.
const cases = [
  { name: 'edge_1x7x5', M: 1, K: 7, N: 5, transposeB: true, seed: 101 },
  { name: 'edge_1x7x5_notranspose', M: 1, K: 7, N: 5, transposeB: false, seed: 102 },
  { name: 'edge_3x17x65', M: 3, K: 17, N: 65, transposeB: true, seed: 201 },
  { name: 'edge_3x17x65_notranspose', M: 3, K: 17, N: 65, transposeB: false, seed: 202 },
  { name: 'edge_4x64x130', M: 4, K: 64, N: 130, transposeB: true, seed: 301 },
  { name: 'edge_4x64x130_notranspose', M: 4, K: 64, N: 130, transposeB: false, seed: 302 },
  {
    name: 'gemma4_e2b_manifest_16x1536x6144',
    manifestRef: 'models/local/gemma-4-e2b-it-q4k-ehf16-af32/manifest.json',
    M: 16,
    K: 1536,
    N: 6144,
    transposeB: true,
    seed: 401,
  },
  {
    name: 'gemma4_e2b_manifest_16x1536x6144_notranspose',
    manifestRef: 'models/local/gemma-4-e2b-it-q4k-ehf16-af32/manifest.json',
    M: 16,
    K: 1536,
    N: 6144,
    transposeB: false,
    seed: 402,
  },
];

const results = [];

try {
  for (const spec of cases) {
    const { name, M, K, N, transposeB, seed, manifestRef = null } = spec;
    const rng = makePrng(seed);
    const weightScale = 0.8 / Math.sqrt(K);
    const inputData = quantizeF16Array(M * K, 0.5, rng);
    const gateData = quantizeF16Array(N * K, weightScale, rng);
    const upData = quantizeF16Array(N * K, weightScale, rng);

    const cpuExpected = computeCpuReference(
      inputData.f32,
      gateData.f32,
      upData.f32,
      M,
      K,
      N,
      transposeB
    );

    const createdBuffers = [];
    const uploadF16Buffer = (bits, label) => {
      const paddedElements = Math.ceil(bits.length / 2) * 2;
      const padded = new Uint16Array(paddedElements);
      padded.set(bits);
      const buffer = device.createBuffer({
        label,
        size: Math.max(16, padded.byteLength),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      createdBuffers.push(buffer);
      device.queue.writeBuffer(buffer, 0, padded);
      return buffer;
    };

    let immediateOut = null;
    let recordedOut = null;
    let unfusedGate = null;
    let unfusedUp = null;
    let unfusedOut = null;
    let recorder = null;

    try {
      const inputBuf = uploadF16Buffer(inputData.bits, `${name}_input`);
      const gateBuf = uploadF16Buffer(gateData.bits, `${name}_w_gate`);
      const upBuf = uploadF16Buffer(upData.bits, `${name}_w_up`);

      const inputTensor = createTensor(inputBuf, 'f16', [M, K], `${name}_input`);
      const weightLayout = transposeB ? 'row' : 'column';
      const weightShape = transposeB ? [N, K] : [K, N];
      const wGate = createWeightBuffer(gateBuf, 'f16', weightLayout, weightShape, `${name}_w_gate`);
      const wUp = createWeightBuffer(upBuf, 'f16', weightLayout, weightShape, `${name}_w_up`);

      // 1. Immediate dispatcher: runFusedGateUpGelu
      immediateOut = await runFusedGateUpGelu(inputTensor, wGate, wUp, {
        M,
        hiddenSize: K,
        intermediateSize: N,
        transposeB,
      });
      assert.equal(immediateOut.dtype, 'f16');
      assert.deepEqual(immediateOut.shape, [M, N]);
      const immediateBits = await readF16Bits(immediateOut.buffer, M * N);

      // 2. Recorded dispatcher: recordFusedGateUpGelu via CommandRecorder
      recorder = new CommandRecorder(device, `parity_${name}`);
      recordedOut = await recordFusedGateUpGelu(recorder, inputTensor, wGate, wUp, {
        M,
        hiddenSize: K,
        intermediateSize: N,
        transposeB,
      });
      await recorder.submitAndWait();
      recorder = null;
      assert.equal(recordedOut.dtype, 'f16');
      assert.deepEqual(recordedOut.shape, [M, N]);
      const recordedBits = await readF16Bits(recordedOut.buffer, M * N);

      // Immediate and recorded outputs must be bit-identical.
      assert.deepEqual(
        recordedBits,
        immediateBits,
        `${name}: recorded and immediate outputs must be bit-identical`
      );

      // Primary authority check: fused GPU vs independent JS f16->f32 gelu_tanh reference.
      const refMetrics = compareF16Bits(
        immediateBits,
        cpuExpected,
        REF_ABS_TOL,
        REF_REL_TOL,
        `${name} vs JS ${GELU_FORM} ref`
      );

      // Secondary comparison: fused GPU vs unfused Doppler GPU path (runMatmul + runGeLU).
      unfusedGate = await runMatmul(inputTensor, wGate, M, N, K, {
        bDtype: 'f16',
        outputDtype: 'f16',
        transposeB,
      });
      unfusedUp = await runMatmul(inputTensor, wUp, M, N, K, {
        bDtype: 'f16',
        outputDtype: 'f16',
        transposeB,
      });
      unfusedOut = await runGeLU(unfusedUp, {
        size: M * N,
        gate: unfusedGate,
      });
      const unfusedBits = await readF16Bits(unfusedOut.buffer, M * N);
      const unfusedF32 = Float32Array.from(unfusedBits, (h) => f16ToF32(h));
      const unfusedMetrics = compareF16Bits(
        immediateBits,
        unfusedF32,
        UNFUSED_ABS_TOL,
        UNFUSED_REL_TOL,
        `${name} vs unfused GPU`
      );

      results.push({
        name,
        ...(manifestRef ? { manifestRef } : {}),
        M,
        K,
        N,
        transposeB,
        immediateRecordedBitEqual: true,
        vsJsRef: {
          maxAbsError: refMetrics.maxAbsError,
          maxRelError: refMetrics.maxRelError,
        },
        vsUnfusedGpu: {
          maxAbsError: unfusedMetrics.maxAbsError,
          maxRelError: unfusedMetrics.maxRelError,
        },
      });
    } finally {
      if (recorder) {
        await recorder.abort().catch(() => {});
      }
      await device.queue.onSubmittedWorkDone().catch(() => {});
      if (immediateOut) releaseBuffer(immediateOut.buffer);
      if (recordedOut) releaseBuffer(recordedOut.buffer);
      if (unfusedGate) releaseBuffer(unfusedGate.buffer);
      if (unfusedUp) releaseBuffer(unfusedUp.buffer);
      if (unfusedOut) releaseBuffer(unfusedOut.buffer);
      for (const buffer of createdBuffers) {
        buffer.destroy();
      }
    }
    assert.equal(
      getBufferPool().getStats().activeBuffers,
      0,
      `${name}: buffer pool must have 0 active buffers after cleanup`
    );
  }

  assert.deepEqual(uncapturedErrors, [], `unexpected uncapturederror events: ${uncapturedErrors.join('; ')}`);

  console.log(JSON.stringify({
    passed: true,
    geluForm: GELU_FORM,
    shaderSha256,
    tolerances: {
      vsJsRef: { abs: REF_ABS_TOL, rel: REF_REL_TOL },
      vsUnfusedGpu: { abs: UNFUSED_ABS_TOL, rel: UNFUSED_REL_TOL },
    },
    adapter: device.adapterInfo ?? null,
    provider: probe.providerReceipt ?? null,
    uncapturedErrorCount: uncapturedErrors.length,
    cases: results,
  }, null, 2));
} finally {
  resetUniformCache(device);
  destroyBufferPool();
  clearPipelineCaches();
  clearShaderCaches();
  destroyDevice();
}
