import assert from 'node:assert/strict';
import { setDevice } from '../../src/gpu/device.js';
import { loadFinalWeights } from '../../src/loader/final-weights-loader.js';

const priorGpuBufferUsage = globalThis.GPUBufferUsage;
const priorGpuBuffer = globalThis.GPUBuffer;
class FakeBuffer {
  constructor(size) { this.size = size; this.destroyed = false; }
  destroy() { this.destroyed = true; }
}
globalThis.GPUBuffer = FakeBuffer;
globalThis.GPUBufferUsage = { STORAGE: 128, COPY_DST: 8 };

const name = 'model.language_model.lm_head.weight';
const location = { dtype: 'Q4_K_M', role: 'lm_head', group: 'head', layout: 'row',
  shape: [248320, 1024], size: 143032320, spans: [
    { shardIndex: 14, offset: 63492288, size: 3616576 },
    { shardIndex: 15, offset: 0, size: 67108864 },
    { shardIndex: 16, offset: 0, size: 67108864 },
    { shardIndex: 17, offset: 0, size: 5198016 },
  ] };
const limit = 134217728;
const normalHead = new Float32Array([1]);

function fixture({ maxStorageBufferBindingSize = limit, fail = false, packed = true } = {}) {
  const buffers = [], writes = [], ranges = [], loaded = [];
  const gpuBuffers = new Set();
  const device = {
    features: new Set(),
    limits: { maxBufferSize: 268435456, maxStorageBufferBindingSize },
    createBindGroup() { return {}; },

    createBuffer({ size }) {
      assert.ok(size <= maxStorageBufferBindingSize);
      const buffer = new FakeBuffer(size);
      buffers.push(buffer);
      return buffer;
    },
    queue: {
      submit() {},
      async onSubmittedWorkDone() {},

      writeBuffer(buffer, dst, bytes, start, size) {
        assert.equal(start, 0);
        assert.ok(dst + size <= buffer.size);
        assert.equal(dst % 4, 0);
        assert.equal(size % 4, 0);
        writes.push({ buffer, dst, size, first: bytes[0], last: bytes[size - 1] });
      },
    },
  };
  setDevice(device);
  const ctx = {
    tensorLocations: new Map([[name, location], ['norm.weight', { role: 'norm', group: 'head' }]]),
    weightRepresentationPlan: { [name]: { complete: true, mode: packed ? 'packed-only' : 'both', dtypes: ['q4k'] } },
    async loadTensor(tensor) { if (tensor === name) loaded.push(tensor); return normalHead; },
    async loadShardRange(index, offset, size) {
      assert.ok(size <= 4 * 1024 * 1024);
      ranges.push({ index, offset, size });
      if (fail && index === 17) throw Error('fixture range failed');
      return new Uint8Array(size).fill(index).buffer;
    },
    shouldStreamLargeWeight: () => false,
    needsNormWeightOffset: () => false,
    resolveWeightLayout: () => 'row',
    modelType: 'embedding',
    embeddings: null,
    tieWordEmbeddings: false,
    gpuBuffers,
    keepF32Weights: false,
    normOffsetDebugLogged: false,
  };
  return { ctx, buffers, writes, ranges, loaded };
}

try {
  const { ctx, buffers, writes, ranges, loaded } = fixture();
  const { lmHead } = await loadFinalWeights(ctx);
  assert.equal(lmHead.kind, 'split_weight_buffer');
  assert.equal(lmHead.dtype, 'q4k');
  assert.deepEqual(lmHead.shape, location.shape);
  assert.equal(buffers.length, 2);
  let rows = 0;
  for (const section of lmHead.sections) {
    assert.equal(section.rowStart, rows);
    assert.equal(section.buffer.size, section.rowCount * 576);
    assert.ok(ctx.gpuBuffers.has(section.buffer));
    rows += section.rowCount;
  }
  assert.equal(rows, location.shape[0]);
  assert.deepEqual(loaded, []);
  assert.equal(writes.reduce((bytes, part) => bytes + part.size, 0), location.size);
  for (const span of location.spans) {
    let next = span.offset;
    for (const range of ranges.filter(range => range.index === span.shardIndex)) {
      assert.equal(range.offset, next);
      next += range.size;
    }
    assert.equal(next, span.offset + span.size);
  }
  assert.equal(writes[0].first, 14);
  assert.equal(writes.at(-1).last, 17);

  for (const options of [{ maxStorageBufferBindingSize: 268435456 }, { packed: false }]) {
    const ordinary = fixture(options);
    assert.equal((await loadFinalWeights(ordinary.ctx)).lmHead, normalHead);
    assert.deepEqual(ordinary.loaded, [name]);
    assert.deepEqual(ordinary.buffers, []);
  }

  const failed = fixture({ fail: true });
  await assert.rejects(loadFinalWeights(failed.ctx), /fixture range failed/);
  assert.equal(failed.buffers.length, 2);
  assert.ok(failed.buffers.every(buffer => buffer.destroyed));
  assert.equal(failed.ctx.gpuBuffers.size, 0);
} finally {
  setDevice(null);
  globalThis.GPUBufferUsage = priorGpuBufferUsage;
  globalThis.GPUBuffer = priorGpuBuffer;
}
