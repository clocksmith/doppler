import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { Worker } from 'node:worker_threads';
import { createOpfsRangeReaders } from '../../src/storage/backends/opfs-range-readers.js';

const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'opfs-readers-'));
const bytesOf = file => Uint8Array.from({ length: 5000 }, (_, index) => (index * 7 + file * 31) & 255);
fs.mkdirSync(path.join(folder, 'nested'));
for (let file = 0; file < 9; file++) fs.writeFileSync(path.join(folder, 'nested', `shard_${file}.bin`), bytesOf(file));

const threads = [], openHandles = new Map(), openings = new Map();
function spawn() {
  const thread = new Worker(new URL('../helpers/opfs-range-worker-thread.js', import.meta.url)), port = {
    onmessage: null, onerror: null, postMessage: message => thread.postMessage(message), terminate: () => thread.terminate() };
  thread.on('message', data => { openHandles.set(thread, data.open); openings.set(thread, { ...data.opened }); port.onmessage?.({ data }); });
  thread.on('error', error => port.onerror?.({ message: error.message }));
  threads.push(thread);
  return port;
}
const held = () => [...openHandles.values()].reduce((sum, count) => sum + count, 0);

const readers = createOpfsRangeReaders({ path: folder }, { spawn });
assert.equal(threads.length, 0, 'no worker starts before the first read');
await Promise.all(Array.from({ length: 200 }, async (_, index) => {
  const file = index % 9, start = (index * 137) % 4000, length = 1 + (index * 53) % 1000;
  assert.deepEqual(new Uint8Array(await readers.read(`nested/shard_${file}.bin`, start, length)), bytesOf(file).slice(start, start + length));
}));
assert.deepEqual(new Uint8Array(await readers.read('nested/shard_3.bin', 4990, null)), bytesOf(3).slice(4990), 'to the end of the file');
assert.deepEqual(new Uint8Array(await readers.read('nested/shard_3.bin', 4990, 100)), bytesOf(3).slice(4990), 'a range past the end stops at the end');
assert.equal(held(), 9, 'each file is opened once');
assert.deepEqual(await Promise.all([2, 6].map(file => readers.sha256(`nested/shard_${file}.bin`))),
  [2, 6].map(file => createHash('sha256').update(bytesOf(file)).digest('hex')), 'a worker hashes a whole file');
await assert.rejects(readers.sha256('nested/none.bin'), { name: 'NotFoundError' });

await readers.release();
assert.equal(held(), 0, 'released files can be written or removed');
fs.writeFileSync(path.join(folder, 'nested', 'shard_0.bin'), bytesOf(5));
assert.deepEqual(new Uint8Array(await readers.read('nested/shard_0.bin', 0, 2000)), bytesOf(5).slice(0, 2000), 'a rewritten file is read again');

await readers.release();
await readers.hold(['nested/shard_7.bin', 'nested/shard_8.bin']);
assert.equal(held(), 2, 'held files are open before any read');
const timesOpened = file => [...openings.values()].reduce((sum, counts) => sum + (counts[`shard_${file}.bin`] ?? 0), 0);
await readers.read('nested/shard_1.bin', 0, 10);
const before = [1, 7, 8].map(timesOpened);
await new Promise(resolve => setTimeout(resolve, 1800));
await Promise.all([1, 7, 8].map(file => readers.read(`nested/shard_${file}.bin`, 0, 10)));
assert.deepEqual([1, 7, 8].map(timesOpened), [before[0] + 1, before[1], before[2]], 'a pause closes other files and keeps held ones open');
await readers.release();
assert.equal(held(), 0, 'a release also closes held files');
await assert.rejects(readers.hold(['nested/none.bin']), { name: 'NotFoundError' });

await assert.rejects(readers.read('nested/none.bin', 0, 1), { name: 'NotFoundError' });
await assert.rejects(readers.read('other/none.bin', 0, 1), { name: 'NotFoundError' });
assert.equal(new Uint8Array(await readers.read('nested/shard_1.bin', 0, 10)).length, 10, 'a missing file does not stop later reads');

const last = readers.read('nested/shard_2.bin', 0, 4000), lastHash = readers.sha256('nested/shard_2.bin');
await readers.close();
assert.equal(await lastHash, createHash('sha256').update(bytesOf(2)).digest('hex'), 'an accepted hash finishes before the workers end');
assert.deepEqual(new Uint8Array(await last), bytesOf(2).slice(0, 4000), 'an accepted read finishes before the workers end');

{ // A browser that ignores read-only mode would lock other tabs out, so the readers refuse it.
  const refused = createOpfsRangeReaders({ path: folder, mode: 'readwrite' }, { spawn });
  await assert.rejects(refused.read('nested/shard_1.bin', 0, 10), { name: 'NotSupportedError' });
  await refused.close();
}
{ // A worker that cannot start reports it once and for every later read.
  const broken = createOpfsRangeReaders({}, { spawn: () => { throw new Error('blocked by policy'); } });
  await assert.rejects(broken.read('a', 0, 1), { name: 'NotSupportedError', message: 'blocked by policy' });
  await assert.rejects(broken.read('a', 0, 1), { name: 'NotSupportedError' });
}
await Promise.all(threads.map(thread => thread.terminate()));
fs.rmSync(folder, { recursive: true, force: true });
console.log('ok opfs range readers');
