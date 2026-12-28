import assert from 'node:assert/strict';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, destroyDevice } from '../../src/gpu/device.js';
import { createTensor } from '../../src/gpu/tensor.js';
import { createWeightBuffer } from '../../src/gpu/weight-buffer.js';
import { acquireBuffer, releaseBuffer, uploadData, readBuffer, getBufferPool } from '../../src/memory/buffer-pool.js';
import { createCommandRecorder } from '../../src/gpu/command-recorder.js';
import { runQwenRouteExperts } from '../../src/inference/pipelines/text/moe/qwen-route-executor.js';
import { executeRoutedExpertChunks } from '../../src/inference/pipelines/text/moe/routed-expert-chunks.js';
import { packedFixture } from '../helpers/q4_0-fixture.js';

const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) throw new Error(`Segmented route test needs physical WebGPU: ${probe.reason}`);
const device = getDevice(), owned = [], errors = [];
device.addEventListener('uncapturederror', event => errors.push(event.error.message));
const upload = data => {
  const buffer = acquireBuffer(data.byteLength); owned.push(buffer); uploadData(buffer, data); return buffer;
};
const E = 3, H = 256, I = 256;
const bank = (dtype, shape) => createWeightBuffer(upload(packedFixture(dtype, shape[0] * shape[1], shape[2])), dtype, 'row', shape);
try {
  const input = createTensor(upload(Float32Array.from({ length: H }, (_, i) => Math.sin(i) * 0.1)), 'f32', [1, H]);
  const original = upload(new Uint32Array([3, 1])), indices = upload(new Uint32Array([0, 0]));
  const slots = upload(new Uint32Array([2, 0])), routes = upload(new Float32Array([0.3, 0.7]));
  const map = upload(new Uint32Array([0xffffffff, 0, 0xffffffff, 2]));
  const gate = bank('q4_0', [E, I, H]), up = bank('q4_0', [E, I, H]);
  const policy = { storageMode: 'compact-decode', compactLayerBytes: null, compactPrefillBytes: 0, routeChunkTokens: 256 };
  for (const dtype of ['q4_0', 'q4_1']) {
    const weights = { numExperts: E, expertFormat: 'qwen3_5', gate, up, down: bank(dtype, [E, H, I]) };
    const options = { inputTensor: input, indicesBuffer: slots, weightsBuffer: routes, weights,
      expectedExpertFormat: 'qwen3_5', numTokens: 1, topK: 2, hiddenSize: H, intermediateSize: I,
      activationDtype: 'f32', hiddenActivation: 'silu', swigluLimit: null, layerIdx: 0 };
    const expectedTensor = await runQwenRouteExperts(options);
    const expected = new Float32Array(await readBuffer(expectedTensor.buffer, H * 4)); releaseBuffer(expectedTensor.buffer);
    const before = getBufferPool().getStats().activeBuffers;
    const recorder = createCommandRecorder('segmented-route-test');
    const outputs = [];
    let preparations = 0;
    const loader = {
      getRoutedExpertCapacity() { return E; },
      async prepareRoutedExperts(_layer, selected) {
        assert.deepEqual(selected, [3, 1], 'Unsubmitted routing copy must be flushed before readback');
        if (outputs.length) assert.deepEqual(new Float32Array(await readBuffer(outputs[0].buffer, H * 4)), expected,
          'Previous expert consumer must complete before bank reuse');
        preparations++;
        return { ...weights, sourceExpertToSlot: map, sourceNumExperts: 4 };
      },
    };
    try {
      for (let pass = 0; pass < 2; pass++) {
        recorder.getEncoder().copyBufferToBuffer(original, 0, indices, 0, 8);
        outputs.push(await executeRoutedExpertChunks({ ...options, phase: 'decode', indicesBuffer: indices }, loader, policy, undefined, recorder));
      }
      await recorder.submitAndWait();
      for (const output of outputs) assert.deepEqual(new Float32Array(await readBuffer(output.buffer, H * 4)), expected);
      assert.equal(preparations, 2);
    } finally { await recorder.abort(); for (const output of outputs) releaseBuffer(output.buffer); }
    assert.equal(getBufferPool().getStats().activeBuffers, before);
    const cancelled = createCommandRecorder('segmented-cancel');
    const controller = new AbortController(); controller.abort();
    await assert.rejects(executeRoutedExpertChunks({ ...options, phase: 'decode' }, loader, policy, controller.signal, cancelled), /abort/i);
    await cancelled.abort();
    const failing = createCommandRecorder('segmented-failure');
    failing.getEncoder().copyBufferToBuffer(original, 0, indices, 0, 8);
    await assert.rejects(executeRoutedExpertChunks({ ...options, phase: 'decode', indicesBuffer: indices },
      { ...loader, async prepareRoutedExperts() { throw new Error('Injected prepare failure'); } }, policy, undefined, failing), /Injected/);
    await failing.abort();
    assert.equal(getBufferPool().getStats().activeBuffers, before);
    console.log(JSON.stringify({ dtype, exact: true, routingFlushed: true, previousConsumerBeforeReuse: true, cancellationCleanup: true }));
  }

  // Physical GPU bit-exactness check for expert-grouped multi-wave prefill (8 experts, 6 tokens, topK=2, capacity=3 -> 3 waves).
  {
    const fullE = 8, cap = 3, T = 6, topK = 2;
    const fullGateRaw = packedFixture('q4_0', fullE * I, H);
    const fullUpRaw = packedFixture('q4_0', fullE * I, H);
    const fullDownRaw = packedFixture('q4_0', fullE * H, I);
    const fullGate = createWeightBuffer(upload(fullGateRaw), 'q4_0', 'row', [fullE, I, H]);
    const fullUp = createWeightBuffer(upload(fullUpRaw), 'q4_0', 'row', [fullE, I, H]);
    const fullDown = createWeightBuffer(upload(fullDownRaw), 'q4_0', 'row', [fullE, H, I]);
    const waveInput = createTensor(upload(Float32Array.from({ length: T * H }, (_, i) => Math.sin(i * 0.13) * 0.25)), 'f32', [T, H]);
    // All 8 unique experts spread across non-adjacent tokens so contiguous packing would reload experts,
    // while disjoint expert waves load each expert exactly once across ceil(8 / 3) = 3 waves.
    const routeIds = new Uint32Array([0, 4, 1, 5, 2, 6, 3, 7, 0, 6, 2, 5]);
    const routeWeightsArr = Float32Array.from({ length: T * topK }, (_, i) => 0.25 + (i % 4) * 0.15);
    const waveIndicesBuf = upload(routeIds);
    const waveWeightsBuf = upload(routeWeightsArr);
    const baseOpts = {
      inputTensor: waveInput, indicesBuffer: waveIndicesBuf, weightsBuffer: waveWeightsBuf,
      expectedExpertFormat: 'qwen3_5', numTokens: T, topK, hiddenSize: H, intermediateSize: I,
      activationDtype: 'f32', hiddenActivation: 'silu', swigluLimit: null, layerIdx: 0, phase: 'prefill',
    };
    const residentOutTensor = await runQwenRouteExperts({
      ...baseOpts, weights: { numExperts: fullE, expertFormat: 'qwen3_5', gate: fullGate, up: fullUp, down: fullDown },
    });
    const residentOut = new Float32Array(await readBuffer(residentOutTensor.buffer, T * H * 4));
    releaseBuffer(residentOutTensor.buffer);

    const expertGateBytes = fullGateRaw.byteLength / fullE;
    const expertUpBytes = fullUpRaw.byteLength / fullE;
    const expertDownBytes = fullDownRaw.byteLength / fullE;
    const capGate = upload(new Uint8Array(cap * expertGateBytes));
    const capUp = upload(new Uint8Array(cap * expertUpBytes));
    const capDown = upload(new Uint8Array(cap * expertDownBytes));
    const capMap = upload(new Uint32Array(fullE).fill(0xffffffff));
    const preparedWaves = [];
    const waveLoader = {
      getResidentRoutedExpertWeights: () => null,
      getRoutedExpertCapacity: () => cap,
      async prepareRoutedExperts(_layer, ids) {
        preparedWaves.push([...ids]);
        const slots = new Uint32Array(fullE).fill(0xffffffff);
        ids.forEach((id, slot) => {
          slots[id] = slot;
          device.queue.writeBuffer(capGate, slot * expertGateBytes, fullGateRaw.subarray(id * expertGateBytes, (id + 1) * expertGateBytes));
          device.queue.writeBuffer(capUp, slot * expertUpBytes, fullUpRaw.subarray(id * expertUpBytes, (id + 1) * expertUpBytes));
          device.queue.writeBuffer(capDown, slot * expertDownBytes, fullDownRaw.subarray(id * expertDownBytes, (id + 1) * expertDownBytes));
        });
        device.queue.writeBuffer(capMap, 0, slots);
        return {
          numExperts: cap, sourceNumExperts: fullE, sourceExpertToSlot: capMap, expertFormat: 'qwen3_5',
          gate: createWeightBuffer(capGate, 'q4_0', 'row', [cap, I, H]),
          up: createWeightBuffer(capUp, 'q4_0', 'row', [cap, I, H]),
          down: createWeightBuffer(capDown, 'q4_0', 'row', [cap, H, I]),
        };
      },
    };
    const poolBefore = getBufferPool().getStats().activeBuffers;
    const tieredPolicy = { storageMode: 'tiered-compact', compactLayerBytes: null, compactPrefillBytes: 0, routeChunkTokens: 256 };
    const waveOutTensor = await executeRoutedExpertChunks(baseOpts, waveLoader, tieredPolicy);
    const waveOut = new Float32Array(await readBuffer(waveOutTensor.buffer, T * H * 4));
    releaseBuffer(waveOutTensor.buffer);
    assert.equal(getBufferPool().getStats().activeBuffers, poolBefore, 'multi-wave prefill leaks zero pool buffers');
    assert.equal(preparedWaves.length, 3, '8 unique experts with capacity=3 execute in 3 disjoint waves');
    assert.equal(preparedWaves.flat().length, 8, 'every unique expert is prepared exactly once');
    assert.deepEqual(waveOut, residentOut, 'multi-wave expert-grouped prefill is bit-exact against full resident');
    console.log(JSON.stringify({ multiWavePrefill: true, waves: preparedWaves.length, preparedExperts: preparedWaves.flat().length, bitExact: true }));
  }
  assert.deepEqual(errors, []);
} finally {
  await device.queue.onSubmittedWorkDone(); for (const buffer of owned) releaseBuffer(buffer); destroyDevice();
}
