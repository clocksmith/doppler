import assert from 'node:assert/strict';
import { readFileRangeInBackend } from '../../src/storage/shards/index.js';

// Enough of IndexedDB to read a stored file: each transaction completes once its requests have settled.
const records = { meta: new Map(), shards: new Map() };
const settle = (request, result) => queueMicrotask(() => { request.result = result; request.onsuccess?.(); });
const database = {
  transaction() {
    const tx = { objectStore: name => ({ get(key) {
      const request = {};
      settle(request, records[name].get(String(key)));
      return request;
    } }) };
    setTimeout(() => tx.oncomplete?.(), 0);
    return tx;
  },
  close() {},
};
const saved = globalThis.indexedDB;
globalThis.indexedDB = { open() { const request = {}; settle(request, database); return request; } };

try {
  const { createIdbStore } = await import('../../src/storage/backends/idb-store.js');
  // Chunks of uneven size, as a streamed download leaves them.
  const bytes = Uint8Array.from({ length: 1000 }, (_, i) => (i * 31 + 7) & 255);
  const cuts = [0, 300, 301, 850, 1000];
  records.meta.set('model:m', { value: true });
  records.meta.set('file:m:weights.bin', { value: { size: bytes.length, chunkCount: cuts.length - 1 } });
  for (let i = 0; i + 1 < cuts.length; i += 1) records.shards.set(`m,weights.bin,${i}`, { data: bytes.slice(cuts[i], cuts[i + 1]) });

  const store = createIdbStore({ dbName: 't', shardStore: 'shards', metaStore: 'meta', chunkSizeBytes: 256 });
  await store.openModel('m', { create: false });
  for (const [offset, length] of [[0, null], [0, 0], [299, 3], [300, 1], [301, 549], [10, 900], [999, 1], [999, 50], [2000, 5]]) {
    const expected = [...bytes.slice(offset, length === null ? undefined : offset + length)];
    // A caller that forbids reading the whole file gets the range.
    const range = await readFileRangeInBackend(store, 'weights.bin', offset, length, true);
    assert.deepEqual([...new Uint8Array(range)], expected, `range ${offset}+${length}`);
    const streamed = [];
    for await (const part of store.readFileRangeStream('weights.bin', offset, length, { chunkBytes: 64 })) {
      assert.ok(part.byteLength <= 64);
      streamed.push(...part);
    }
    assert.deepEqual(streamed, expected, `stream ${offset}+${length}`);
  }
  await assert.rejects(store.readFileRange('none.bin', 0, 1), /File not found: none\.bin/);
} finally {
  if (saved === undefined) delete globalThis.indexedDB; else globalThis.indexedDB = saved;
}

console.log('idb-store-range.test: ok');
