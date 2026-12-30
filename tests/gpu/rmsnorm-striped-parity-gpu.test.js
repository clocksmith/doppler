import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { CommandRecorder } from '../../src/gpu/command-recorder.js';
import { createTensor } from '../../src/gpu/tensor.js';
import { createWeightBuffer } from '../../src/gpu/weight-buffer.js';
import { runRMSNorm, recordRMSNorm, selectRMSNormKernel } from '../../src/gpu/kernels/rmsnorm.js';
import { unifiedKernelWrapper } from '../../src/gpu/kernels/kernel-execution.js';
import { acquireBuffer, releaseBuffer, uploadData, readBuffer } from '../../src/memory/buffer-pool.js';
import { float32ToFloat16, float16ToFloat32 } from '../../src/formats/float16.js';
import { rmsNormRef } from '../kernels/reference/rmsnorm.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';

const requireGpu = process.argv.includes('--require-gpu');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`rmsnorm-striped-parity-gpu: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
const caps = getKernelCapabilities();
const errors = [];
device.addEventListener('uncapturederror', (event) => errors.push(event.error.message));

function makeData(length, step, scale, phase = 0) {
  return Float32Array.from({ length }, (_, i) => Math.sin(i * step + phase + (i % 13) * 0.07) * scale);
}

function packF16Weights(f32Weights) {
  const packedCount = Math.ceil(f32Weights.length / 2);
  const u16 = new Uint16Array(packedCount * 2);
  for (let i = 0; i < f32Weights.length; i++) u16[i] = float32ToFloat16(f32Weights[i]);
  return u16;
}

function rmsNormCpuF64({
  input,
  residual,
  weights,
  numTokens,
  size,
  eps,
  weightOffset,
  preResidual,
  postResidual,
  outputScale,
}) {
  const out = new Float64Array(numTokens * size);
  const prenorm = new Float64Array(numTokens * size);
  for (let t = 0; t < numTokens; t++) {
    const base = t * size;
    let sumSq = 0;
    for (let i = 0; i < size; i++) {
      const x = preResidual ? input[base + i] + residual[base + i] : input[base + i];
      prenorm[base + i] = x;
      sumSq += x * x;
    }
    const invRms = 1 / Math.sqrt(sumSq / size + eps);
    for (let i = 0; i < size; i++) {
      const w = weightOffset ? 1 + weights[i] : weights[i];
      let val = prenorm[base + i] * invRms * w;
      if (postResidual) val += residual[base + i];
      out[base + i] = val * outputScale;
    }
  }
  return { out, prenorm };
}

try {
  const summary = { inverseRoot: {}, f32Cases: [], f16Cases: [], bypassCases: [] };

  // 1. Inverse-root fixture (H=1024) via both runRMSNorm and recordRMSNorm.
  // Keep tests/fixtures/rmsnorm-inverse-root.json untouched (browser kernel-suite also
  // imports its maxAbsoluteError). Allow 2 ULPs at [2, 4) (2^-21 = 4.76837158203125e-7):
  // W3C WGSL Floating-Point Accuracy allows up to 2 ULP for f32 inverseSqrt(x), and
  // Intel Arc 140V (D3D12 driver 32.0.101.8331) reaches 2^-21 at index 54 (value ~3.17).
  {
    const fixture = JSON.parse(await readFile(new URL('../fixtures/rmsnorm-inverse-root.json', import.meta.url), 'utf8'));
    const inverseRootTolerance = Math.max(fixture.maxAbsoluteError, 2 ** -21);
    const decode = (operand, Typed) => {
      const bytes = Buffer.from(operand.data, 'base64');
      const digest = createHash('sha256').update(bytes).digest('hex');
      assert.equal(digest, operand.sha256, 'rmsnorm-inverse-root operand hash mismatch');
      return new Typed(bytes.buffer, bytes.byteOffset, bytes.byteLength / Typed.BYTES_PER_ELEMENT);
    };
    const input = decode(fixture.input, Float32Array);
    const packedWeights = decode(fixture.weight, Uint16Array);
    const weights = Float32Array.from(packedWeights, (v) => float16ToFloat32(v) + Number(fixture.weightOffset));
    const expected = rmsNormRef(input, weights, 1, fixture.hiddenSize, fixture.epsilon);
    const step = { op: 'input_norm', kernel: 'rmsnorm.wgsl', entry: 'main' };
    const options = {
      batchSize: 1,
      hiddenSize: fixture.hiddenSize,
      rmsNormWeightOffset: fixture.weightOffset,
      role: 'input_norm',
      section: 'layer',
      phase: 'prefill',
      layerIdx: 0,
      kernelPath: { activationDtype: 'f32', prefill: { steps: [step] }, decode: { steps: [step] } },
    };
    const inputBuffer = acquireBuffer(input.byteLength);
    const weightBuffer = acquireBuffer(packedWeights.byteLength);
    uploadData(inputBuffer, input);
    uploadData(weightBuffer, packedWeights);
    const tensor = createTensor(inputBuffer, 'f32', [1, fixture.hiddenSize]);
    const weight = createWeightBuffer(weightBuffer, 'f16', 'row', [fixture.hiddenSize]);
    try {
      for (const recorded of [false, true]) {
        const recorder = recorded ? new CommandRecorder(device, 'rmsnorm_inv_root') : null;
        let output;
        try {
          output = recorded
            ? await recordRMSNorm(recorder, tensor, weight, fixture.epsilon, options)
            : await runRMSNorm(tensor, weight, fixture.epsilon, options);
          if (recorder) await recorder.submitAndWait();
          const actual = new Float32Array(await readBuffer(output.buffer, input.byteLength));
          let maxAbs = 0;
          for (let i = 0; i < expected.length; i++) {
            const err = Math.abs(actual[i] - expected[i]);
            assert(Number.isFinite(actual[i]) && err <= inverseRootTolerance,
              `inverse-root (${recorded ? 'record' : 'run'}) [${i}]: ${actual[i]} vs ${expected[i]} (err=${err})`);
            maxAbs = Math.max(maxAbs, err);
          }
          summary.inverseRoot[recorded ? 'recorded' : 'immediate'] = maxAbs;
        } finally {
          if (output) releaseBuffer(output.buffer);
          if (recorder) await recorder.abort();
        }
      }
    } finally {
      releaseBuffer(weightBuffer);
      releaseBuffer(inputBuffer);
    }
  }

  // 2. F32 rmsnorm.wgsl (default=main, cached=main_cached, subgroup=main_subgroup) across sizes & flags.
  const f32Cases = [
    { variant: 'default', size: 128, numTokens: 4 },
    { variant: 'default', size: 257, numTokens: 4, weightF16: true, weightOffset: true, outputScale: 0.375 },
    { variant: 'default', size: 300, numTokens: 4, preResidual: true, outputPrenorm: true },
    { variant: 'default', size: 768, numTokens: 4, postResidual: true },
    { variant: 'default', size: 1152, numTokens: 4, weightOffset: true },
    { variant: 'default', size: 1536, numTokens: 4, preResidual: true, outputPrenorm: true, weightF16: true },
    { variant: 'default', size: 2048, numTokens: 4, preResidual: true, outputPrenorm: true, outputScale: 1.25 },
    { variant: 'default', size: 2052, numTokens: 4, postResidual: true, weightF16: true },
    { variant: 'default', size: 2560, numTokens: 4 },
    { variant: 'default', size: 4096, numTokens: 4, preResidual: true, outputPrenorm: true },
    { variant: 'default', size: 4608, numTokens: 3, preResidual: true, outputPrenorm: true },
    { variant: 'default', size: 4609, numTokens: 3, preResidual: true, outputPrenorm: true, weightF16: true },
    { variant: 'residual', size: 257, numTokens: 4, preResidual: true, outputPrenorm: true, weightF16: true },
    { variant: 'residual', size: 1152, numTokens: 4, postResidual: true, weightOffset: true },
    { variant: 'residual', size: 2048, numTokens: 4, preResidual: true, outputPrenorm: true, outputScale: 0.5 },
    { variant: 'residual', size: 2052, numTokens: 4, postResidual: true },
    { variant: 'residual', size: 4096, numTokens: 4, preResidual: true, outputPrenorm: true },
    { variant: 'residual', size: 4608, numTokens: 3, preResidual: true, outputPrenorm: true, weightOffset: true },
    ...(caps.hasSubgroups ? [
      { variant: 'subgroup', size: 257, numTokens: 4, weightF16: true, outputScale: 0.75 },
      { variant: 'subgroup', size: 768, numTokens: 4, postResidual: true },
      { variant: 'subgroup', size: 2048, numTokens: 4, preResidual: true, outputPrenorm: true },
      { variant: 'subgroup', size: 2052, numTokens: 4, weightOffset: true },
      { variant: 'subgroup', size: 4096, numTokens: 4, preResidual: true, outputPrenorm: true },
      { variant: 'subgroup', size: 4609, numTokens: 3, preResidual: true, outputPrenorm: true },
    ] : []),
  ];

  const eps = 1e-6;
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const makeBuf = (data, owned) => {
    const buf = device.createBuffer({ size: Math.max(16, data.byteLength), usage });
    device.queue.writeBuffer(buf, 0, data);
    owned.push(buf);
    return buf;
  };

  for (const c of f32Cases) {
    const {
      variant, size, numTokens,
      preResidual = false, outputPrenorm = false, postResidual = false,
      weightOffset = false, weightF16 = false, outputScale = 1,
    } = c;
    const owned = [];
    try {
      const inputData = makeData(numTokens * size, 0.23, 2.5, 0.1);
      const residualData = makeData(numTokens * size, 0.17, 1.7, 0.9);
      const rawWeights = Float32Array.from({ length: size }, (_, i) => (weightOffset ? 0.0 : 1.0) + Math.sin(i * 0.11) * 0.4);
      const packedWeights = weightF16 ? packF16Weights(rawWeights) : null;
      const effectiveWeights = weightF16
        ? Float32Array.from({ length: size }, (_, i) => float16ToFloat32(packedWeights[i]))
        : rawWeights;
      const { out: expectedOut, prenorm: expectedPrenorm } = rmsNormCpuF64({
        input: inputData,
        residual: residualData,
        weights: effectiveWeights,
        numTokens,
        size,
        eps,
        weightOffset,
        preResidual,
        postResidual,
        outputScale,
      });

      const inputBuf = makeBuf(inputData, owned);
      const weightBuf = makeBuf(weightF16 ? packedWeights : rawWeights, owned);
      const outBuf = makeBuf(new Float32Array(numTokens * size), owned);
      const residualBuf = makeBuf(residualData, owned);
      const prenormBuf = makeBuf(new Float32Array(numTokens * size), owned);

      await unifiedKernelWrapper(
        'rmsnorm',
        device,
        variant,
        [inputBuf, weightBuf, outBuf, residualBuf],
        {
          size,
          num_tokens: numTokens,
          eps,
          has_residual: postResidual ? 1 : 0,
          token_stride: numTokens,
          output_scale: outputScale,
          _pad1: 0,
          _pad2: 0,
        },
        [numTokens, 1, 1],
        {
          RMS_NORM_OFFSET: weightOffset,
          WEIGHT_IS_F16: weightF16,
          PRE_RESIDUAL: preResidual,
          OUTPUT_PRENORM: outputPrenorm,
        },
        [{ binding: 5, buffer: prenormBuf }]
      );

      const gotOut = new Float32Array(await readBuffer(outBuf, numTokens * size * 4));
      let maxOutErr = 0;
      let maxRefMag = 0;
      for (let i = 0; i < expectedOut.length; i++) {
        assert(Number.isFinite(gotOut[i]), `non-finite output at ${i} for ${JSON.stringify(c)}`);
        maxRefMag = Math.max(maxRefMag, Math.abs(expectedOut[i]));
        maxOutErr = Math.max(maxOutErr, Math.abs(gotOut[i] - expectedOut[i]));
      }
      assert(maxRefMag > 0.1, `trivially zero output for ${JSON.stringify(c)}`);
      assert(maxOutErr <= 2e-5 * Math.max(1, maxRefMag), `${JSON.stringify(c)} maxOutErr=${maxOutErr}`);

      let maxPrenormErr = 0;
      if (preResidual && outputPrenorm) {
        const gotPrenorm = new Float32Array(await readBuffer(prenormBuf, numTokens * size * 4));
        for (let i = 0; i < expectedPrenorm.length; i++) {
          assert(Number.isFinite(gotPrenorm[i]), `non-finite prenorm at ${i}`);
          maxPrenormErr = Math.max(maxPrenormErr, Math.abs(gotPrenorm[i] - expectedPrenorm[i]));
        }
        assert(maxPrenormErr <= 1e-6, `${JSON.stringify(c)} maxPrenormErr=${maxPrenormErr}`);
      }
      summary.f32Cases.push({ variant, size, maxOutErr, maxPrenormErr });
    } finally {
      for (const b of owned) b.destroy();
    }
  }

  // 3. Cache boundary 4608 (uses residual/main_cached) vs 4609 (bypasses cache) through runRMSNorm with residual.
  for (const [size, expectCached] of [[4608, true], [4609, false]]) {
    const owned = [];
    try {
      const inputData = makeData(size, 0.29, 2.0, 0.3);
      const residualData = makeData(size, 0.13, 1.5, 0.7);
      const weightData = Float32Array.from({ length: size }, (_, i) => 0.8 + Math.sin(i * 0.05) * 0.3);
      const inputBuf = makeBuf(inputData, owned);
      const residualBuf = makeBuf(residualData, owned);
      const weightBuf = makeBuf(weightData, owned);
      const inputTensor = createTensor(inputBuf, 'f32', [1, size]);
      const residualTensor = createTensor(residualBuf, 'f32', [1, size]);
      const weight = createWeightBuffer(weightBuf, 'f32', 'row', [size]);
      const opts = { batchSize: 1, hiddenSize: size, residual: residualTensor, rmsNormWeightOffset: false };
      const selected = selectRMSNormKernel(opts, false);
      if (expectCached) assert.equal(selected, 'residual');
      else assert.notEqual(selected, 'residual');
      const output = await runRMSNorm(inputTensor, weight, eps, opts);
      try {
        const got = new Float32Array(await readBuffer(output.buffer, size * 4));
        const { out: expected } = rmsNormCpuF64({
          input: inputData,
          residual: residualData,
          weights: weightData,
          numTokens: 1,
          size,
          eps,
          weightOffset: false,
          preResidual: false,
          postResidual: true,
          outputScale: 1,
        });
        let maxErr = 0;
        for (let i = 0; i < size; i++) maxErr = Math.max(maxErr, Math.abs(got[i] - expected[i]));
        assert(maxErr <= 2e-5, `cache boundary size=${size} (${selected}) maxErr=${maxErr}`);
        summary.bypassCases.push({ size, selected, maxErr });
      } finally {
        releaseBuffer(output.buffer);
      }
    } finally {
      for (const b of owned) b.destroy();
    }
  }

  // 4. F16 rmsnorm_f16.wgsl#main across all 3 striped loops (local_max, local_sum_sq, output).
  if (caps.hasF16) {
    const f16Cases = [
      { size: 257, numTokens: 4, weightF16: true, weightOffset: true, outputScale: 0.75 },
      { size: 768, numTokens: 4, postResidual: true },
      { size: 1536, numTokens: 4, preResidual: true, outputPrenorm: true, weightF16: true },
      { size: 2048, numTokens: 4, preResidual: true, outputPrenorm: true },
      { size: 2052, numTokens: 4, postResidual: true, weightOffset: true },
      { size: 4096, numTokens: 4, preResidual: true, outputPrenorm: true },
      { size: 4608, numTokens: 3, weightF16: true },
    ];
    for (const c of f16Cases) {
      const {
        size, numTokens,
        preResidual = false, outputPrenorm = false, postResidual = false,
        weightOffset = false, weightF16 = false, outputScale = 1,
      } = c;
      const owned = [];
      try {
        const amplitudes = [0.25, 4, 32, 128];
        const inputF16 = new Uint16Array(Math.ceil((numTokens * size) / 2) * 2);
        const residualF16 = new Uint16Array(inputF16.length);
        const inputF32 = new Float32Array(numTokens * size);
        const residualF32 = new Float32Array(numTokens * size);
        for (let t = 0; t < numTokens; t++) {
          const amp = amplitudes[t % amplitudes.length];
          for (let i = 0; i < size; i++) {
            const idx = t * size + i;
            inputF16[idx] = float32ToFloat16(Math.sin(idx * 0.071 + t * 0.31) * amp);
            residualF16[idx] = float32ToFloat16(Math.cos(idx * 0.053 + t * 0.19) * (amp * 0.5));
            inputF32[idx] = float16ToFloat32(inputF16[idx]);
            residualF32[idx] = float16ToFloat32(residualF16[idx]);
          }
        }
        const rawWeights = Float32Array.from({ length: size }, (_, i) => (weightOffset ? 0.0 : 1.0) + Math.sin(i * 0.11) * 0.25);
        const packedWeights = packF16Weights(rawWeights);
        const effectiveWeights = Float32Array.from({ length: size }, (_, i) => float16ToFloat32(packedWeights[i]));
        const { out: expectedOut, prenorm: expectedPrenorm } = rmsNormCpuF64({
          input: inputF32,
          residual: residualF32,
          weights: effectiveWeights,
          numTokens,
          size,
          eps,
          weightOffset,
          preResidual,
          postResidual,
          outputScale,
        });

        const inputBuf = makeBuf(inputF16, owned);
        const weightBuf = makeBuf(weightF16 ? packedWeights : rawWeights, owned);
        const outBuf = makeBuf(new Uint16Array(inputF16.length), owned);
        const residualBuf = makeBuf(residualF16, owned);
        const prenormBuf = makeBuf(new Uint16Array(inputF16.length), owned);

        await unifiedKernelWrapper(
          'rmsnorm',
          device,
          'default_f16',
          [inputBuf, weightBuf, outBuf, residualBuf],
          {
            size,
            num_tokens: numTokens,
            eps,
            has_residual: postResidual ? 1 : 0,
            token_stride: numTokens,
            output_scale: outputScale,
            _pad1: 0,
            _pad2: 0,
          },
          [numTokens, 1, 1],
          {
            RMS_NORM_OFFSET: weightOffset,
            WEIGHT_IS_F16: weightF16,
            PRE_RESIDUAL: preResidual,
            OUTPUT_PRENORM: outputPrenorm,
          },
          [{ binding: 5, buffer: prenormBuf }]
        );

        const gotOutU16 = new Uint16Array(await readBuffer(outBuf, inputF16.byteLength));
        let maxOutErr = 0;
        let maxRefMag = 0;
        for (let i = 0; i < numTokens * size; i++) {
          const val = float16ToFloat32(gotOutU16[i]);
          assert(Number.isFinite(val), `non-finite f16 output at ${i} for ${JSON.stringify(c)}`);
          maxRefMag = Math.max(maxRefMag, Math.abs(expectedOut[i]));
          maxOutErr = Math.max(maxOutErr, Math.abs(val - expectedOut[i]));
        }
        assert(maxOutErr <= 0.02 * Math.max(1, maxRefMag), `f16 ${JSON.stringify(c)} maxOutErr=${maxOutErr} mag=${maxRefMag}`);

        let maxPrenormErr = 0;
        if (preResidual && outputPrenorm) {
          const gotPrenormU16 = new Uint16Array(await readBuffer(prenormBuf, inputF16.byteLength));
          for (let i = 0; i < numTokens * size; i++) {
            const val = float16ToFloat32(gotPrenormU16[i]);
            assert(Number.isFinite(val), `non-finite f16 prenorm at ${i}`);
            const expectedF16 = float16ToFloat32(float32ToFloat16(expectedPrenorm[i]));
            maxPrenormErr = Math.max(maxPrenormErr, Math.abs(val - expectedF16));
          }
          assert(maxPrenormErr <= 1e-3 * Math.max(1, maxRefMag), `f16 prenorm err=${maxPrenormErr}`);
        }
        summary.f16Cases.push({ size, maxOutErr, maxPrenormErr });
      } finally {
        for (const b of owned) b.destroy();
      }
    }
  }

  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ passed: true, ...summary }));
} finally {
  await destroyDevice();
  await releaseNodeWebGPU();
}
