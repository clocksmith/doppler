// A large tensor is uploaded in small chunks. The device must get to finish them along the way,
// or the process keeps copies of the whole tensor. A small tensor must not pay for a wait.
import assert from 'node:assert/strict';
import { setDevice } from '../../src/gpu/device.js';
import { destroyBufferPool } from '../../src/memory/buffer-pool.js';
import { _assembleShardDataToGpuBuffer } from '../../src/loader/model-executor.js';

globalThis.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
const MiB = 1024 * 1024;
const chunk = new Uint8Array(4 * MiB);

async function upload(location) {
  let unfinished = 0;
  const seen = { most: 0, written: 0, waits: 0 };
  destroyBufferPool();
  setDevice({
    features: new Set(),
    limits: { maxBufferSize: 2 ** 32, maxStorageBufferBindingSize: 2 ** 32 - 4 },
    lost: new Promise(() => {}),
    createBuffer: ({ size, usage }) => ({ size, usage, destroy() {} }),
    createBindGroup: (descriptor) => descriptor,
    queue: {
      submit() {},
      writeBuffer(buffer, offset, bytes) {
        assert.equal(offset, seen.written, 'chunks are written in order');
        seen.written += bytes.byteLength;
        unfinished += bytes.byteLength;
        seen.most = Math.max(seen.most, unfinished);
      },
      async onSubmittedWorkDone() { seen.waits += 1; unfinished = 0; },
    },
  }, { platformConfig: null });
  await _assembleShardDataToGpuBuffer.call({
    _loadingConfig: { storage: { backend: { streaming: { readChunkBytes: chunk.byteLength } } } },
    shardCache: { async *streamRange(shard, offset, length) {
      for (let at = 0; at < length; at += chunk.byteLength) yield chunk.subarray(0, Math.min(chunk.byteLength, length - at));
    } },
  }, location, 'tensor');
  return seen;
}

try {
  for (const [label, location] of [
    ['one range', { shardIndex: 0, offset: 0, size: 200 * MiB }],
    ['many ranges', { size: 200 * MiB, spans: Array.from({ length: 10 }, (_, shardIndex) => ({ shardIndex, offset: 0, size: 20 * MiB })) }],
  ]) {
    assert.deepEqual(await upload(location), { most: 64 * MiB, written: 200 * MiB, waits: 3 }, label);
  }
  assert.deepEqual(await upload({ shardIndex: 0, offset: 0, size: 20 * MiB }), { most: 20 * MiB, written: 20 * MiB, waits: 0 }, 'small tensor');
} finally {
  destroyBufferPool();
  setDevice(null);
}
console.log('upload-wait.test: ok');
