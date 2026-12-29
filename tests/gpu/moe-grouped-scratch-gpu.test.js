import assert from 'node:assert/strict';

// Real WebGPU parity test for WS3a recorder-local scratch reuse in executeGroupedPrefill.
// Alternates dense routes (many experts / high chunk count) and skewed routes (single expert /
// low chunk count) inside a single CommandRecorder and checks 0 bitwise F32 diffs vs fresh
// immediate execution, distinct caller-owned scatter outputs, and flat scratch allocations.

const { probeNodeGPU } = await import('../helpers/gpu-probe.js');
const probe = await probeNodeGPU();
if (!probe.ready) {
  console.log(`moe-grouped-scratch-gpu.test: skipped (${probe.reason})`);
  process.exit(0);
}

const { getDevice, destroyDevice } = await import('../../src/gpu/device.js');
const { CommandRecorder } = await import('../../src/gpu/command-recorder.js');
const { createTensor } = await import('../../src/gpu/tensor.js');
const { createWeightBuffer } = await import('../../src/gpu/weight-buffer.js');
const { executeGroupedPrefill } = await import('../../src/inference/pipelines/text/moe/grouped-prefill.js');
const { getBufferPool, releaseBuffer, readBuffer } = await import('../../src/memory/buffer-pool.js');
const { ggufBlockBytes } = await import('../../src/formats/gguf/block-storage.js');

const device = getDevice();
const pool = getBufferPool(device);
const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
const owned = [];

let seed = 0x2f6e2b1;
const random = () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed / 4294967296;
};

function makeQ40Bank(experts, rows, cols) {
  const blocks = cols / 32;
  const totalBytes = ggufBlockBytes([experts, rows, cols], 'q4_0');
  const padded = Math.ceil(totalBytes / 4) * 4;
  const data = new Uint8Array(padded);
  for (let i = 0; i < totalBytes; i++) data[i] = (random() * 256) | 0;
  for (let b = 0; b < experts * rows * blocks; b++) {
    data[b * 18 + 1] = 0x20 | (data[b * 18 + 1] & 3);
  }
  const buffer = device.createBuffer({ size: padded, usage });
  device.queue.writeBuffer(buffer, 0, data);
  owned.push(buffer);
  return createWeightBuffer(buffer, 'q4_0', 'row', [experts, rows, cols], 'q4_0_bank');
}

function uploadTyped(typed) {
  const bytes = new Uint8Array(Math.ceil(Math.max(typed.byteLength, 16) / 4) * 4);
  bytes.set(new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength));
  const buffer = device.createBuffer({ size: bytes.byteLength, usage });
  device.queue.writeBuffer(buffer, 0, bytes);
  owned.push(buffer);
  return buffer;
}

const numTokens = 19;
const numExperts = 16;
const topK = 4;
const hiddenSize = 128;
const intermediateSize = 64;
const numRoutes = numTokens * topK;

// Four layers alternating dense (all 16 experts active -> high chunk count)
// and heavily skewed (only experts 0..3 active -> low chunk count) with distinct inputs/weights.
const layers = [0, 1, 2, 3].map((layerIdx) => {
  const skewed = layerIdx % 2 === 1;
  const indices = new Uint32Array(numRoutes);
  const routingWeights = new Float32Array(numRoutes);
  for (let t = 0; t < numTokens; t++) {
    for (let k = 0; k < topK; k++) {
      indices[t * topK + k] = skewed ? k : (t * topK + k) % numExperts;
      routingWeights[t * topK + k] = 0.1 + 0.2 * k;
    }
  }
  const inputData = Float32Array.from({ length: numTokens * hiddenSize }, () => random() * 2 - 1);
  return {
    layerIdx,
    inputTensor: createTensor(uploadTyped(inputData), 'f32', [numTokens, hiddenSize], `in_${layerIdx}`),
    indicesBuffer: uploadTyped(indices),
    weightsBuffer: uploadTyped(routingWeights),
    weights: {
      numExperts,
      gate: makeQ40Bank(numExperts, intermediateSize, hiddenSize),
      up: makeQ40Bank(numExperts, intermediateSize, hiddenSize),
      down: makeQ40Bank(numExperts, hiddenSize, intermediateSize),
    },
  };
});

const errors = [];
device.addEventListener('uncapturederror', (event) => errors.push(event.error.message));

try {
  // Reference: immediate execution (recorder = null, fresh buffers per layer).
  const expectedOutputs = [];
  for (const layer of layers) {
    const out = await executeGroupedPrefill(null, {
      ...layer,
      numTokens,
      topK,
      hiddenSize,
      intermediateSize,
      hiddenActivation: 'silu',
      swigluLimit: null,
      kernelPath: null,
      phase: 'prefill',
    });
    const raw = await readBuffer(out.buffer, numTokens * hiddenSize * 4);
    expectedOutputs.push(new Uint32Array(raw));
    releaseBuffer(out.buffer);
  }

  // Candidate: all 4 alternating dense/skewed layers recorded into ONE CommandRecorder.
  const recorder = new CommandRecorder(device, 'ws3a_grouped_scratch_gpu');
  const recordedOutputs = [];
  let pooledAfterLayer0 = 0;
  for (let i = 0; i < layers.length; i++) {
    const out = await executeGroupedPrefill(recorder, {
      ...layers[i],
      numTokens,
      topK,
      hiddenSize,
      intermediateSize,
      hiddenActivation: 'silu',
      swigluLimit: null,
      kernelPath: null,
      phase: 'prefill',
    });
    recordedOutputs.push(out);
    if (i === 0) {
      pooledAfterLayer0 = recorder.getStats().pooledBufferCount;
    } else {
      assert.equal(
        recorder.getStats().pooledBufferCount,
        pooledAfterLayer0,
        `layer ${i} must reuse the exact same scratch buffers without growing recorder pooledBufferCount`
      );
    }
  }
  assert.equal(
    new Set(recordedOutputs.map((t) => t.buffer)).size,
    layers.length,
    'each layer must return a distinct caller-owned scatter buffer'
  );

  await recorder.submitAndWait();

  for (let i = 0; i < layers.length; i++) {
    const raw = await readBuffer(recordedOutputs[i].buffer, numTokens * hiddenSize * 4);
    const actualBits = new Uint32Array(raw);
    assert.deepEqual(actualBits, expectedOutputs[i], `layer ${i} must be bit-exact vs immediate execution`);
    releaseBuffer(recordedOutputs[i].buffer);
  }

  assert.equal(pool.getStats().activeBuffers, 0, 'all scratch and output buffers cleanly released');
  assert.deepEqual(errors, []);
  console.log('moe-grouped-scratch-gpu.test: ok (4 alternating dense/skewed layers, 0 bitwise diffs, 0 scratch growth)');
} finally {
  for (const buffer of owned) buffer.destroy();
  destroyDevice();
}
