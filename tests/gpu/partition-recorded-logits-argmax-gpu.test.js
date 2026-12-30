import assert from 'node:assert/strict';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, destroyDevice } from '../../src/gpu/device.js';
import { createCommandRecorder } from '../../src/gpu/command-recorder.js';
import { createWeightBuffer } from '../../src/gpu/weight-buffer.js';
import { acquireBuffer, releaseBuffer, readBuffer, uploadData, getBufferPool } from '../../src/memory/buffer-pool.js';
import { recordLogitsGPU } from '../../src/inference/pipelines/text/logits/gpu.js';
import { recordArgmax } from '../../src/gpu/kernels/sample.js';
import { sampleCapsuleLogits } from '../../src/inference/generation-step.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';

const requireGpu = process.argv.includes('--require-gpu');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`partition-recorded-logits-argmax-gpu: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
const gpuErrors = [];
device.addEventListener('uncapturederror', (event) => gpuErrors.push(event.error.message));

function makeGpuBuf(data, label, owned) {
  const buf = acquireBuffer(Math.max(16, data.byteLength), undefined, label);
  uploadData(buf, data);
  owned.push(buf);
  return buf;
}

const origSubmit = device.queue.submit.bind(device.queue);
let submitCount = 0;
device.queue.submit = function countedSubmit(commandBuffers) {
  submitCount += 1;
  return origSubmit(commandBuffers);
};

const summary = [];
try {
  // Exercise both single-pass (vocab <= 65536) and multi-workgroup reduce (vocab > 65536) argmax paths,
  // with padTokenId masking, exact lower-index tie-breaking, single softcap application, and all-NaN sentinel.
  const cases = [
    { name: 'single_pass_pad_and_tie', vocabSize: 512, hiddenSize: 64, padTokenId: 7, tiePair: [19, 411], softcap: 30.0 },
    { name: 'two_pass_reduce_pad_and_tie', vocabSize: 66048, hiddenSize: 64, padTokenId: 3, tiePair: [40000, 65999], softcap: 30.0 },
    { name: 'single_pass_no_softcap', vocabSize: 512, hiddenSize: 64, padTokenId: null, tiePair: [128, 384], softcap: null },
  ];

  for (const tc of cases) {
    const owned = [];
    const beforeBytes = getBufferPool().getStats().resources.active.bytes;
    try {
      const hiddenData = Float32Array.from({ length: tc.hiddenSize }, (_, i) => Math.sin((i + 1) * 0.23) * 0.75);
      const normData = Float32Array.from({ length: tc.hiddenSize }, (_, i) => 0.8 + 0.05 * Math.cos(i * 0.17));
      const lmHeadData = new Float32Array(tc.vocabSize * tc.hiddenSize);
      for (let v = 0; v < tc.vocabSize; v++) {
        const scale = ((v % 97) - 48) * 0.02;
        const base = v * tc.hiddenSize;
        for (let d = 0; d < tc.hiddenSize; d++) {
          lmHeadData[base + d] = scale * Math.sin((d + 1) * 0.23);
        }
      }
      // Make padTokenId (when set) the highest raw logit so masking is strictly exercised.
      if (tc.padTokenId !== null) {
        const base = tc.padTokenId * tc.hiddenSize;
        for (let d = 0; d < tc.hiddenSize; d++) lmHeadData[base + d] = hiddenData[d] * 8.0;
      }
      // Create an exact tie between two tokens above all non-pad rows -> lower index must win.
      for (const tieToken of tc.tiePair) {
        const base = tieToken * tc.hiddenSize;
        for (let d = 0; d < tc.hiddenSize; d++) lmHeadData[base + d] = hiddenData[d] * 4.0;
      }

      const hiddenBufA = makeGpuBuf(hiddenData, 'hidden_a', owned);
      const hiddenBufB = makeGpuBuf(hiddenData, 'hidden_b', owned);
      const normBuf = makeGpuBuf(normData, 'final_norm', owned);
      const lmHeadBuf = makeGpuBuf(lmHeadData, 'lm_head', owned);
      const weights = {
        finalNorm: normBuf,
        lmHead: createWeightBuffer(lmHeadBuf, 'f32', 'row', [tc.vocabSize, tc.hiddenSize], 'lm_head'),
        lmHeadBias: null,
      };
      const config = {
        hiddenSize: tc.hiddenSize,
        vocabSize: tc.vocabSize,
        normalizationType: 'rmsnorm',
        finalNormBiasTensor: null,
        rmsNormEps: 1e-5,
        rmsNormWeightOffset: false,
        useTiedEmbeddings: false,
        embeddingVocabSize: null,
        finalLogitSoftcapping: tc.softcap,
        logitInputScale: 1,
        logitOutputScale: 1,
        activationDtype: 'f32',
        executionPhase: 'decode',
      };

      // Part A: single compute submit for recordLogitsGPU + separate readBuffer -> CPU sampleCapsuleLogits.
      const recA = createCommandRecorder('partition_recorded_part_a');
      submitCount = 0;
      const logitsA = await recordLogitsGPU(recA, hiddenBufA, 1, weights, config, null, { applySoftcap: true });
      await recA.submitAndWait();
      const partAComputeSubmits = submitCount;
      assert.equal(partAComputeSubmits, 1, `${tc.name}: Part A must issue exactly 1 compute submit`);
      assert.equal(logitsA.logitsDtype, 'f32');
      let cpuLogits;
      try {
        cpuLogits = new Float32Array(await readBuffer(logitsA.logitsBuffer, tc.vocabSize * 4));
      } finally {
        releaseBuffer(logitsA.logitsBuffer);
      }
      const partATotalSubmits = submitCount;
      assert.equal(partATotalSubmits, 2, `${tc.name}: Part A compute + readBuffer is 2 total submits`);
      const cpuToken = sampleCapsuleLogits(
        cpuLogits,
        [],
        { temperature: 0, topK: 0, topP: 1, repetitionPenalty: 1, repetitionPenaltyWindow: 0, presencePenalty: 0, suppressTokenIds: [] },
        { padTokenId: tc.padTokenId }
      );
      assert.equal(cpuToken, Math.min(...tc.tiePair), `${tc.name}: CPU tie-break + pad masking selects lower tie index`);
      if (tc.softcap) {
        // Verify softcap was applied once (bounded by softcap).
        assert.ok(Math.abs(cpuLogits[cpuToken]) <= tc.softcap + 1e-4);
      }

      // Part B: single total submit for recordLogitsGPU + recordArgmax + 4-byte copy to MAP_READ staging.
      const recB = createCommandRecorder('partition_recorded_part_b');
      submitCount = 0;
      const logitsB = await recordLogitsGPU(recB, hiddenBufB, 1, weights, config, null, { applySoftcap: true });
      const sampleOut = await recordArgmax(recB, logitsB.logitsBuffer, logitsB.vocabSize, {
        padTokenId: tc.padTokenId,
        logitSoftcap: null,
        logitsDtype: logitsB.logitsDtype,
        outputIndex: 0,
      });
      recB.trackTemporaryBuffer(logitsB.logitsBuffer);
      recB.trackTemporaryBuffer(sampleOut);
      const staging = device.createBuffer({
        label: 'partition_recorded_4b_staging',
        size: 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      let mapped = false;
      let gpuToken;
      try {
        recB.getEncoder().copyBufferToBuffer(sampleOut, 0, staging, 0, 4);
        await recB.submitAndWait();
        await staging.mapAsync(GPUMapMode.READ);
        mapped = true;
        gpuToken = new Uint32Array(staging.getMappedRange(0, 4))[0];
      } finally {
        try { if (mapped) staging.unmap(); }
        finally { staging.destroy(); }
      }
      const partBTotalSubmits = submitCount;
      assert.equal(partBTotalSubmits, 1, `${tc.name}: Part B must execute in 1 total queue.submit through 4-byte readback`);
      assert.equal(gpuToken, cpuToken, `${tc.name}: GPU 4B argmax (${gpuToken}) must match CPU sampleCapsuleLogits (${cpuToken})`);
      summary.push({ name: tc.name, vocabSize: tc.vocabSize, tokenId: gpuToken, partAComputeSubmits, partATotalSubmits, partBTotalSubmits });
    } finally {
      for (const b of owned) releaseBuffer(b);
    }
    const afterBytes = getBufferPool().getStats().resources.active.bytes;
    assert.equal(afterBytes, beforeBytes, `${tc.name}: no leaked pooled GPU buffers`);
  }

  // All-NaN logits -> GPU recordArgmax writes 0xffffffff sentinel.
  {
    const owned = [];
    const nanLogits = makeGpuBuf(new Float32Array(512).fill(Number.NaN), 'nan_logits', owned);
    const rec = createCommandRecorder('partition_recorded_nan_sentinel');
    submitCount = 0;
    const sampleOut = await recordArgmax(rec, nanLogits, 512, {
      padTokenId: null,
      logitSoftcap: null,
      logitsDtype: 'f32',
      outputIndex: 0,
    });
    rec.trackTemporaryBuffer(sampleOut);
    const staging = device.createBuffer({
      label: 'partition_recorded_nan_staging',
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    let mapped = false;
    let rawId;
    try {
      rec.getEncoder().copyBufferToBuffer(sampleOut, 0, staging, 0, 4);
      await rec.submitAndWait();
      await staging.mapAsync(GPUMapMode.READ);
      mapped = true;
      rawId = new Uint32Array(staging.getMappedRange(0, 4))[0];
    } finally {
      try { if (mapped) staging.unmap(); }
      finally { staging.destroy(); }
      for (const b of owned) releaseBuffer(b);
    }
    assert.equal(submitCount, 1);
    assert.equal(rawId, 0xffffffff, 'all-NaN logits must write 0xffffffff sentinel');
  }

  assert.deepEqual(gpuErrors, [], `WebGPU validation errors: ${gpuErrors.join('; ')}`);
  console.log(JSON.stringify({ test: 'partition-recorded-logits-argmax-gpu', passed: true, summary }));
} finally {
  device.queue.submit = origSubmit;
  destroyDevice();
  releaseNodeWebGPU();
}
