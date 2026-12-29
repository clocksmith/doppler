import assert from 'node:assert/strict';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, getKernelCapabilities, destroyDevice } from '../../src/gpu/device.js';
import { unifiedKernelWrapper } from '../../src/gpu/kernels/kernel-execution.js';
import { readBuffer } from '../../src/memory/buffer-pool.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';

const requireGpu = process.argv.includes('--require-gpu');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`softmax-striped-parity-gpu: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
const caps = getKernelCapabilities();
const gpuErrors = [];
device.addEventListener('uncapturederror', (event) => gpuErrors.push(event.error.message));

const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const CANARY_F32 = 4242.5;
const CANARY_COUNT = 16;

function makeBuf(data, owned) {
  const buf = device.createBuffer({ size: Math.max(16, data.byteLength), usage });
  device.queue.writeBuffer(buf, 0, data);
  owned.push(buf);
  return buf;
}

function makePoisonedF32(count, owned, tailCount = CANARY_COUNT) {
  const arr = new Float32Array(count + tailCount);
  arr.fill(Number.NaN, 0, count);
  arr.fill(CANARY_F32, count);
  return makeBuf(arr, owned);
}

function makeLogits(outerSize, innerSize, phase = 0) {
  const out = new Float32Array(outerSize * innerSize);
  for (let r = 0; r < outerSize; r++) {
    const base = r * innerSize;
    for (let i = 0; i < innerSize; i++) {
      out[base + i] = Math.sin((i + 1) * 0.173 + r * 1.13 + phase) * 4.5
        + Math.cos((i % 29) * 0.31 - r * 0.7) * 1.25;
    }
  }
  return out;
}

function softmaxCpuF64(input, outerSize, innerSize, temperature) {
  const out = new Float64Array(outerSize * innerSize);
  for (let r = 0; r < outerSize; r++) {
    const base = r * innerSize;
    let maxVal = -Infinity;
    for (let i = 0; i < innerSize; i++) {
      const scaled = input[base + i] / temperature;
      if (scaled > maxVal) maxVal = scaled;
    }
    let sum = 0;
    for (let i = 0; i < innerSize; i++) {
      const e = Math.exp(input[base + i] / temperature - maxVal);
      out[base + i] = e;
      sum += e;
    }
    const invSum = sum > 0 ? 1 / sum : 0;
    for (let i = 0; i < innerSize; i++) {
      out[base + i] *= invSum;
    }
  }
  return out;
}

async function verifyCase(
  variant,
  input,
  outerSize,
  innerSize,
  temperature,
  wg,
  { absTol = 1e-7, relTol = 1e-5, sumTol = 5e-6, l1Tol = 5e-6, overDispatchRows = 0, label }
) {
  const owned = [];
  try {
    const total = outerSize * innerSize;
    const tailCount = overDispatchRows * innerSize + CANARY_COUNT;
    const inBuf = makeBuf(input, owned);
    const outBuf = makePoisonedF32(total, owned, tailCount);
    await unifiedKernelWrapper(
      'softmax',
      device,
      variant,
      [inBuf, outBuf],
      { inner_size: innerSize, outer_size: outerSize, temperature, _pad: 0 },
      [outerSize + overDispatchRows, 1, 1],
      { WORKGROUP_SIZE: wg }
    );
    const got = new Float32Array(await readBuffer(outBuf, (total + tailCount) * 4));
    for (let i = total; i < total + tailCount; i++) {
      assert.equal(got[i], CANARY_F32, `${label} canary corrupted at ${i}: ${got[i]}`);
    }
    const ref = softmaxCpuF64(input, outerSize, innerSize, temperature);
    let maxAbs = 0;
    let maxSumErr = 0;
    let maxL1 = 0;
    for (let r = 0; r < outerSize; r++) {
      const base = r * innerSize;
      let rowSum = 0;
      let rowL1 = 0;
      for (let i = 0; i < innerSize; i++) {
        const g = got[base + i];
        const w = ref[base + i];
        assert.ok(Number.isFinite(g) && g >= 0 && g <= 1.0 + 1e-5, `${label}[${r},${i}] invalid prob: ${g}`);
        rowSum += g;
        const err = Math.abs(g - w);
        rowL1 += err;
        assert.ok(
          err <= absTol + relTol * Math.abs(w),
          `${label}[${r},${i}] got=${g} want=${w} err=${err} (tol=${absTol + relTol * Math.abs(w)})`
        );
        if (err > maxAbs) maxAbs = err;
      }
      const sumErr = Math.abs(rowSum - 1.0);
      assert.ok(sumErr <= sumTol, `${label} row ${r} mass err=${sumErr} (sum=${rowSum}, tol=${sumTol})`);
      assert.ok(rowL1 <= l1Tol, `${label} row ${r} L1 err=${rowL1} > ${l1Tol}`);
      if (sumErr > maxSumErr) maxSumErr = sumErr;
      if (rowL1 > maxL1) maxL1 = rowL1;
    }
    return { maxAbs, maxSumErr, maxL1 };
  } finally {
    owned.forEach((buf) => buf.destroy());
  }
}

const variants = caps.hasSubgroups ? ['default', 'subgroup'] : ['default'];
const summary = {};

try {
  // Directly exercise main & main_subgroup across small (<=WG), boundary, odd wide,
  // vocab-scale widths, WG=64/256 overrides, over-dispatched canary rows, and temperatures.
  const shapeCases = [
    { outer: 3, inner: 1, temp: 1.0, wg: 64, over: 1 },
    { outer: 3, inner: 1, temp: 0.5, wg: 256, over: 1 },
    { outer: 4, inner: 63, temp: 1.0, wg: 64, over: 1 },
    { outer: 3, inner: 64, temp: 0.7, wg: 64, over: 1 },
    { outer: 4, inner: 65, temp: 2.5, wg: 64, over: 1 },
    { outer: 3, inner: 127, temp: 0.05, wg: 64, over: 0 },
    { outer: 3, inner: 129, temp: 2.0, wg: 64, over: 1 },
    { outer: 4, inner: 255, temp: 1.0, wg: 256, over: 1 },
    { outer: 3, inner: 256, temp: 0.5, wg: 256, over: 1 },
    { outer: 4, inner: 257, temp: 2.5, wg: 256, over: 1 },
    { outer: 3, inner: 511, temp: 0.05, wg: 256, over: 0 },
    { outer: 3, inner: 513, temp: 0.7, wg: 256, over: 1 },
    { outer: 4, inner: 1024, temp: 1.0, wg: 256, over: 1 },
    { outer: 3, inner: 4096, temp: 0.7, wg: 256, over: 0 },
    { outer: 2, inner: 32000, temp: 1.0, wg: 256, over: 0 },
    { outer: 2, inner: 128256, temp: 0.7, wg: 256, over: 0 },
    { outer: 2, inner: 128257, temp: 1.0, wg: 256, over: 0 },
  ];

  for (const variant of variants) {
    summary[variant] = {
      shapeMaxAbs: 0,
      shapeMaxSumErr: 0,
      shapeMaxL1: 0,
      sparsePeakMaxAbs: 0,
      sparsePeakMaxSumErr: 0,
      denseControlMaxSumErr: 0,
      sameBucketMaxAbs: 0,
      sameBucketMaxSumErr: 0,
      stressMaxAbs: 0,
      stressMaxSumErr: 0,
    };

    for (const c of shapeCases) {
      const input = makeLogits(c.outer, c.inner, c.temp);
      const res = await verifyCase(variant, input, c.outer, c.inner, c.temp, c.wg, {
        overDispatchRows: c.over,
        label: `softmax(${variant},inner=${c.inner},wg=${c.wg},t=${c.temp})`,
      });
      summary[variant].shapeMaxAbs = Math.max(summary[variant].shapeMaxAbs, res.maxAbs);
      summary[variant].shapeMaxSumErr = Math.max(summary[variant].shapeMaxSumErr, res.maxSumErr);
      summary[variant].shapeMaxL1 = Math.max(summary[variant].shapeMaxL1, res.maxL1);
    }

    // Power-of-two temperatures (0.5, 2.0) + T=1.0 on large +/- offsets, ties, tail max, wide range.
    for (const [inner, temp] of [[1024, 0.5], [1024, 2.0], [32000, 1.0]]) {
      const rows = [
        new Float32Array(inner),
        new Float32Array(inner).fill(1000),
        new Float32Array(inner).fill(-1000),
        Float32Array.from({ length: inner }, (_, i) => (i === inner - 1 ? 100 : -100)),
        Float32Array.from({ length: inner }, (_, i) => (i === 0 || i === inner - 1 || i === 256 ? 25 : -100)),
        Float32Array.from({ length: inner }, (_, i) => -100 + (200 * i) / (inner - 1)),
        Float32Array.from({ length: inner }, (_, i) => -1e5 + Math.sin(i * 0.23) * 3.0),
      ];
      const input = new Float32Array(rows.length * inner);
      rows.forEach((row, idx) => input.set(row, idx * inner));
      const res = await verifyCase(variant, input, rows.length, inner, temp, 256, {
        overDispatchRows: inner === 1024 ? 1 : 0,
        label: `softmax-stress(${variant},inner=${inner},t=${temp})`,
      });
      summary[variant].stressMaxAbs = Math.max(summary[variant].stressMaxAbs, res.maxAbs);
      summary[variant].stressMaxSumErr = Math.max(summary[variant].stressMaxSumErr, res.maxSumErr);
    }

    // Wide same-lane tail-loss regressions (width=128256, T=1.0, WG=256 and WG=64):
    // 1. Sparse peak at lane 0 + 500/2003 tail terms at -16.7 (and order-control peak at last active slot)
    // 2. Threshold adversary at 1e-3 (x[0]=0, x[WG]=-6.91, tail=-16.7)
    // 3. Dense control: x[0]=0, x[1..WG-1]=-0.68, all remaining x=-17.4
    for (const wg of [256, 64]) {
      const width = 128256;
      const lastSlot = Math.floor((width - 1) / wg) * wg;

      const sparseFirst = new Float32Array(width).fill(-1000);
      sparseFirst[0] = 0;
      for (let i = wg; i < width; i += wg) sparseFirst[i] = Math.fround(-16.7);

      const sparseLast = new Float32Array(width).fill(-1000);
      for (let i = 0; i < lastSlot; i += wg) sparseLast[i] = Math.fround(-16.7);
      sparseLast[lastSlot] = 0;

      const midAdversary = new Float32Array(width).fill(-1000);
      midAdversary[0] = 0;
      midAdversary[wg] = Math.fround(-6.91);
      for (let i = wg * 2; i < width; i += wg) midAdversary[i] = Math.fround(-16.7);

      const sparseBatch = new Float32Array(width * 3);
      sparseBatch.set(sparseFirst, 0);
      sparseBatch.set(sparseLast, width);
      sparseBatch.set(midAdversary, width * 2);
      const rSparse = await verifyCase(variant, sparseBatch, 3, width, 1.0, wg, {
        absTol: 1e-7,
        relTol: 1e-5,
        sumTol: 2e-6,
        l1Tol: 2e-6,
        label: `softmax-sparse-peak(${variant},wg=${wg})`,
      });
      summary[variant].sparsePeakMaxAbs = Math.max(summary[variant].sparsePeakMaxAbs, rSparse.maxAbs);
      summary[variant].sparsePeakMaxSumErr = Math.max(summary[variant].sparsePeakMaxSumErr, rSparse.maxSumErr);

      const denseControl = new Float32Array(width).fill(Math.fround(-17.4));
      denseControl[0] = 0;
      for (let i = 1; i < wg; i++) denseControl[i] = Math.fround(-0.68);
      const rDense = await verifyCase(variant, denseControl, 1, width, 1.0, wg, {
        absTol: 1e-7,
        relTol: 1e-5,
        sumTol: 2e-6,
        l1Tol: 2e-6,
        label: `softmax-dense-control(${variant},wg=${wg})`,
      });
      summary[variant].denseControlMaxSumErr = Math.max(summary[variant].denseControlMaxSumErr, rDense.maxSumErr);
    }

    // Same-bucket sparse tied peaks regressions (all nonzero exp terms in sum_hi, same lane):
    for (const [width, wg, peaks, tail] of [
      [128256, 256, 16, -4.58],
      [128256, 256, 17, -4.58],
      [248320, 256, 32, -4.59],
      [128256, 64, 64, -4.60],
    ]) {
      const sameBucket = new Float32Array(width).fill(-1000);
      for (let i = 0; i < width; i += wg) {
        sameBucket[i] = i < peaks * wg ? 0 : Math.fround(tail);
      }
      const rSame = await verifyCase(variant, sameBucket, 1, width, 1.0, wg, {
        absTol: 1e-7,
        relTol: 1e-5,
        sumTol: 2e-6,
        l1Tol: 2e-6,
        label: `softmax-same-bucket(${variant},n=${width},wg=${wg},peaks=${peaks})`,
      });
      summary[variant].sameBucketMaxAbs = Math.max(summary[variant].sameBucketMaxAbs, rSame.maxAbs);
      summary[variant].sameBucketMaxSumErr = Math.max(summary[variant].sameBucketMaxSumErr, rSame.maxSumErr);
    }
  }

  assert.deepEqual(gpuErrors, [], `WebGPU validation errors: ${gpuErrors.join('; ')}`);
  console.log(JSON.stringify({ test: 'softmax-striped-parity-gpu', passed: true, summary }));
} finally {
  destroyDevice();
  releaseNodeWebGPU();
}
