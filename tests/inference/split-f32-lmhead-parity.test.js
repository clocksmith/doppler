import assert from 'node:assert/strict';
import { getDevice, destroyDevice } from '../../src/gpu/device.js';
import { createTensor } from '../../src/gpu/tensor.js';
import { createWeightBuffer, createSplitWeightBuffer } from '../../src/gpu/weight-buffer.js';
import { runMatmul } from '../../src/gpu/kernels/matmul.js';
import { computeSplitLogitsGPU } from '../../src/inference/pipelines/text/logits/gpu.js';
import { acquireBuffer, releaseBuffer, readBuffer, uploadData, getBufferPool, destroyBufferPool } from '../../src/memory/buffer-pool.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';
import { probeNodeGPU } from '../helpers/gpu-probe.js';

function argmax(values, offset, length) {
  let bestIndex = 0;
  let bestValue = -Infinity;
  for (let i = 0; i < length; i += 1) {
    const v = values[offset + i];
    if (v > bestValue) {
      bestValue = v;
      bestIndex = i;
    }
  }
  return bestIndex;
}

const gpu = await probeNodeGPU();
if (!gpu.ready) {
  assert.ok(!process.argv.includes('--require-gpu'), gpu.reason);
  console.log(`split-f32-lmhead-parity.test: skipped (${gpu.reason})`);
  process.exit(0);
}

const vocabSize = 37;
const hiddenSize = 64;
const splitRow = 19;
const weights = Float32Array.from(
  { length: vocabSize * hiddenSize },
  (_, i) => Math.sin(i * 0.13) * 0.35 + Math.cos(i * 0.07) * 0.2
);

const ownedBuffers = [];
const kernelPath = {
  id: 'split-f32-lmhead-parity',
  activationDtype: 'f32',
  decode: {
    steps: [{ op: 'lm_head', kernel: 'matmul_f32.wgsl', entry: 'main', precision: { inputDtype: 'f32', outputDtype: 'f32' } }],
  },
  prefill: {
    steps: [{ op: 'lm_head_prefill', kernel: 'matmul_f32.wgsl', entry: 'main', precision: { inputDtype: 'f32', outputDtype: 'f32' } }],
  },
};

try {
  const device = getDevice();
  const fullWeightBuffer = acquireBuffer(weights.byteLength, undefined, 'split_f32_full');
  ownedBuffers.push(fullWeightBuffer);
  uploadData(fullWeightBuffer, weights);
  const fullWeight = createWeightBuffer(fullWeightBuffer, 'f32', 'row', [vocabSize, hiddenSize], 'lm_head_full');

  const sec0Rows = weights.subarray(0, splitRow * hiddenSize);
  const sec1Rows = weights.subarray(splitRow * hiddenSize);
  const sec0Buffer = device.createBuffer({
    label: 'split_f32_sec0',
    size: sec0Rows.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const sec1Buffer = device.createBuffer({
    label: 'split_f32_sec1',
    size: sec1Rows.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(sec0Buffer, 0, sec0Rows.buffer, sec0Rows.byteOffset, sec0Rows.byteLength);
  device.queue.writeBuffer(sec1Buffer, 0, sec1Rows.buffer, sec1Rows.byteOffset, sec1Rows.byteLength);

  const splitWeight = createSplitWeightBuffer(
    [
      { buffer: sec0Buffer, rowStart: 0, rowCount: splitRow },
      { buffer: sec1Buffer, rowStart: splitRow, rowCount: vocabSize - splitRow },
    ],
    'f32',
    'row',
    [vocabSize, hiddenSize],
    'lm_head_split'
  );

  try {
    for (const numTokens of [1, 3]) {
      const inputValues = Float32Array.from(
        { length: numTokens * hiddenSize },
        (_, i) => Math.cos(i * 0.19 + numTokens) * 0.5
      );
      const inputBuffer = acquireBuffer(inputValues.byteLength, undefined, `split_f32_in_${numTokens}`);
      ownedBuffers.push(inputBuffer);
      uploadData(inputBuffer, inputValues);
      const inputTensor = createTensor(inputBuffer, 'f32', [numTokens, hiddenSize], `in_${numTokens}`);

      const role = numTokens === 1 ? 'lm_head' : 'lm_head_prefill';
      const refTensor = await runMatmul(inputTensor, fullWeight, numTokens, vocabSize, hiddenSize, {
        transposeB: 'auto',
        role,
        kernelPath,
        outputDtype: 'f32',
      });
      ownedBuffers.push(refTensor.buffer);
      const refLogits = new Float32Array(await readBuffer(refTensor.buffer, numTokens * vocabSize * 4));

      const splitLogits = await computeSplitLogitsGPU(
        inputTensor,
        splitWeight,
        numTokens,
        hiddenSize,
        vocabSize,
        vocabSize,
        null,
        null,
        kernelPath,
        null
      );

      assert.equal(splitLogits.length, refLogits.length);
      let maxAbsDiff = 0;
      for (let i = 0; i < refLogits.length; i += 1) {
        maxAbsDiff = Math.max(maxAbsDiff, Math.abs(splitLogits[i] - refLogits[i]));
      }
      assert.ok(maxAbsDiff <= 1e-5, `M=${numTokens} maxAbsDiff=${maxAbsDiff} exceeded 1e-5`);

      for (let t = 0; t < numTokens; t += 1) {
        const refArgmax = argmax(refLogits, t * vocabSize, vocabSize);
        const splitArgmax = argmax(splitLogits, t * vocabSize, vocabSize);
        assert.equal(splitArgmax, refArgmax, `M=${numTokens} token=${t} argmax mismatch`);
      }
    }
    console.log('split-f32-lmhead-parity.test: ok (decode M=1 & prefill M=3)');
  } finally {
    sec0Buffer.destroy();
    sec1Buffer.destroy();
  }
} finally {
  const device = getDevice();
  if (device) {
    await device.queue.onSubmittedWorkDone();
  }
  for (const buffer of ownedBuffers) {
    releaseBuffer(buffer);
  }
  await getBufferPool().settleDeferredDestruction();
  destroyBufferPool();
  destroyDevice();
  await releaseNodeWebGPU();
}
