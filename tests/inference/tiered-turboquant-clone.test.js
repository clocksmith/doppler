import assert from 'node:assert/strict';

globalThis.GPUBufferUsage = {
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
  INDIRECT: 0x0100,
  QUERY_RESOLVE: 0x0200,
};

const { TieredKVCache } = await import('../../src/inference/kv-cache/tiered.js');
const { setDevice } = await import('../../src/gpu/device.js');

class FakeBuffer {
  constructor({ label = '', size, usage }) {
    this.label = label;
    this.size = size;
    this.usage = usage;
    this.destroyed = false;
    this.data = new Uint8Array(size);
  }

  destroy() {
    this.destroyed = true;
  }
}

function copyBytes(src, srcOffset, dst, dstOffset, size) {
  dst.data.set(src.data.subarray(srcOffset, srcOffset + size), dstOffset);
}

function writePattern(buffer, size, seed) {
  for (let i = 0; i < size; i++) {
    buffer.data[i] = (seed + i) & 0xff;
  }
}

function createFakeDevice() {
  const buffers = [];
  return {
    buffers,
    queue: {
      submit(commandBuffers) {
        for (const buffer of commandBuffers) {
          for (const op of buffer.ops) {
            if (op.type === 'copyBufferToBuffer') {
              copyBytes(op.src, op.srcOffset, op.dst, op.dstOffset, op.size);
            }
          }
        }
      },
      writeBuffer(buffer, offset, data) {
        const bytes = data instanceof ArrayBuffer
          ? new Uint8Array(data)
          : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        buffer.data.set(bytes, offset);
      },
      onSubmittedWorkDone() {
        return Promise.resolve();
      },
    },
    features: new Set(['shader-f16']),
    limits: {
      maxStorageBufferBindingSize: 1 << 28,
      maxBufferSize: 1 << 28,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupSizeY: 1,
      maxComputeWorkgroupSizeZ: 1,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupStorageSize: 16384,
      maxStorageBuffersPerShaderStage: 16,
      maxUniformBufferBindingSize: 65536,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    createBindGroup() {
      return {};
    },
    createBuffer(descriptor) {
      const buffer = new FakeBuffer(descriptor);
      buffers.push(buffer);
      return buffer;
    },
    createCommandEncoder() {
      const ops = [];
      return {
        copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
          ops.push({ type: 'copyBufferToBuffer', src, srcOffset, dst, dstOffset, size });
        },
        finish() {
          return { ops };
        },
      };
    },
  };
}

const device = createFakeDevice();
setDevice(device, { platformConfig: null });

try {
  assert.throws(
    () => new TieredKVCache({
      numLayers: 1,
      numHeads: 1,
      headDim: 64,
      maxSeqLen: 16,
      useGPU: true,
      layout: 'tiered',
      kvDtype: 'f16',
      pageSize: 4,
      tiering: {
        mode: 'turboquant-prod',
        hotWindow: 4,
        coldPageSize: 4,
        coldDtype: 'f16',
        compression: {
          mode: 'turboquant-prod',
          blockSize: 1,
          bitWidth: 4,
          prodMode: true,
        },
        gating: {
          mode: 'force-on',
          minAluBwRatio: 0,
        },
      },
    }),
    /turboquant-prod.*disabled until first-token divergence is fixed/
  );
  assert.throws(
    () => new TieredKVCache({
      numLayers: 1,
      numHeads: 1,
      headDim: 64,
      maxSeqLen: 16,
      useGPU: true,
      layout: 'tiered',
      kvDtype: 'f16',
      pageSize: 4,
      tiering: {
        mode: 'turboquant',
        hotWindow: 4,
        coldPageSize: 4,
        coldDtype: 'f16',
        compression: {
          mode: 'turboquant',
          blockSize: 1,
          bitWidth: 4,
          prodMode: true,
        },
        gating: {
          mode: 'force-on',
          minAluBwRatio: 0,
        },
      },
    }),
    /prodMode=true is disabled until first-token divergence is fixed/
  );

  const cache = new TieredKVCache({
    numLayers: 1,
    numHeads: 1,
    headDim: 64,
    maxSeqLen: 16,
    useGPU: true,
    layout: 'tiered',
    kvDtype: 'f16',
    pageSize: 4,
    tiering: {
      mode: 'turboquant',
      hotWindow: 4,
      coldPageSize: 4,
      coldDtype: 'f16',
      compression: {
        mode: 'turboquant',
        blockSize: 1,
        bitWidth: 4,
        prodMode: false,
      },
      gating: {
        mode: 'force-on',
        minAluBwRatio: 0,
      },
    },
  });

  const layer = cache.coldLayers[0];
  const usedTokens = 3;
  const packedBytes = usedTokens * cache.numHeads * cache.coldPackedStride * 4;
  const scaleBytes = usedTokens * cache.numHeads * 2;

  layer.seqLen = usedTokens;
  cache.currentSeqLen = 7;
  cache.totalTokensSeen = 7;

  writePattern(layer.keysPackedGPU, packedBytes, 11);
  writePattern(layer.valuesPackedGPU, packedBytes, 23);
  writePattern(layer.scalesKGPU, scaleBytes, 37);
  writePattern(layer.scalesVGPU, scaleBytes, 41);

  const sourceBuffers = device.buffers.filter(buffer => !buffer.destroyed);
  const createBuffer = device.createBuffer;
  device.createBuffer = (descriptor) => {
    if (descriptor.label === 'kv_cache_cold_scales_v_layer_0') throw new Error('cold allocation failed');
    return createBuffer(descriptor);
  };
  assert.throws(() => cache.clone(), /cold allocation failed/);
  assert.deepEqual(device.buffers.filter(buffer => !buffer.destroyed), sourceBuffers);
  device.createBuffer = createBuffer;

  const submit = device.queue.submit;
  device.queue.submit = () => { throw new Error('cold clone submission failed'); };
  assert.throws(() => cache.clone(), /cold clone submission failed/);
  assert.deepEqual(device.buffers.filter(buffer => !buffer.destroyed), sourceBuffers);
  device.queue.submit = submit;

  const cloned = cache.clone();
  const clonedLayer = cloned.coldLayers[0];

  assert.equal(cloned.currentSeqLen, cache.currentSeqLen);
  assert.equal(cloned.totalTokensSeen, cache.totalTokensSeen);
  assert.equal(clonedLayer.seqLen, layer.seqLen);

  assert.deepEqual(
    Array.from(clonedLayer.keysPackedGPU.data.slice(0, packedBytes)),
    Array.from(layer.keysPackedGPU.data.slice(0, packedBytes))
  );
  assert.deepEqual(
    Array.from(clonedLayer.valuesPackedGPU.data.slice(0, packedBytes)),
    Array.from(layer.valuesPackedGPU.data.slice(0, packedBytes))
  );
  assert.deepEqual(
    Array.from(clonedLayer.scalesKGPU.data.slice(0, scaleBytes)),
    Array.from(layer.scalesKGPU.data.slice(0, scaleBytes))
  );
  assert.deepEqual(
    Array.from(clonedLayer.scalesVGPU.data.slice(0, scaleBytes)),
    Array.from(layer.scalesVGPU.data.slice(0, scaleBytes))
  );

  assert.equal(cloned.rotationMatrixBuffer, cache.rotationMatrixBuffer);
  assert.equal(cloned.codebookCentroidsBuffer, cache.codebookCentroidsBuffer);
  assert.equal(cloned.codebookBoundariesBuffer, cache.codebookBoundariesBuffer);
  assert.equal(cloned.qjlMatrixBuffer, null);

  cloned.destroy();
  assert.ok(sourceBuffers.every(buffer => !buffer.destroyed));
  cache.destroy();
  assert.ok(device.buffers.every(buffer => buffer.destroyed));

  const paged = new TieredKVCache({
    numLayers: 1, numHeads: 1, headDim: 2, maxSeqLen: 8, useGPU: true,
    layout: 'tiered', kvDtype: 'f16', pageSize: 2,
    tiering: { mode: 'fp16', hotWindow: 2, coldPageSize: 2, coldDtype: 'f16',
      compression: { mode: 'none', blockSize: 1 }, gating: { mode: 'force-off' } },
  });
  const input = new FakeBuffer({ size: 8 });
  input.data.set([1, 2, 3, 4, 5, 6, 7, 8]);
  await paged.updateFromGPU(0, input, input, 0, 2);
  const pagedSourceBuffers = device.buffers.filter(buffer => !buffer.destroyed);

  device.createBuffer = (descriptor) => {
    if (descriptor.label === 'kv_cache_values_paged_layer_0') throw new Error('paged cold clone failed');
    return createBuffer(descriptor);
  };
  assert.throws(() => paged.clone(), /paged cold clone failed/);
  assert.deepEqual(device.buffers.filter(buffer => !buffer.destroyed), pagedSourceBuffers);
  device.createBuffer = createBuffer;

  const resumed = paged.clone();
  input.data.set([9, 10, 11, 12]);
  await resumed.updateFromGPU(0, input, input, 2, 1);
  assert.equal(resumed.currentSeqLen, 3);
  assert.deepEqual([...resumed.getGPUBuffers(0).hotKeysGPU.data], [9, 10, 11, 12, 5, 6, 7, 8]);
  assert.equal(paged.currentSeqLen, 2);
  assert.deepEqual([...paged.getGPUBuffers(0).hotKeysGPU.data], [1, 2, 3, 4, 5, 6, 7, 8]);
  resumed.destroy();
  paged.destroy();
  assert.ok(device.buffers.every(buffer => buffer.destroyed));
} finally {
  setDevice(null);
}

console.log('tiered-turboquant-clone.test: ok');
