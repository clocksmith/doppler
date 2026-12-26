// Node ends the process, without an error to catch, when one read asks for more than 2 GiB - 1 bytes.
// Files that large must be read in several calls. The file here is simulated: no bytes are written or read.
import assert from 'node:assert/strict';
import fsPromises from 'node:fs/promises';
import { syncBuiltinESMExports } from 'node:module';
import { createNodeFileAccess } from '../../src/storage/node-file-access.js';

const LIMIT = 0x7fff_ffff;
const size = LIMIT + 4096;
const reads = [];
const open = fsPromises.open;
fsPromises.open = async () => ({
  stat: async () => ({ size }),
  read: async (_buffer, position, length, filePosition) => {
    assert.ok(length <= LIMIT, `one read asked for ${length} bytes`);
    reads.push({ position, length, filePosition });
    return { bytesRead: length };
  },
  close: async () => {},
});
syncBuiltinESMExports();
const access = createNodeFileAccess();
try {
  const bytes = await access.readRange('large.bin');
  assert.equal(bytes.byteLength, size);
  assert.deepEqual(reads, [
    { position: 0, length: LIMIT, filePosition: 0 },
    { position: LIMIT, length: 4096, filePosition: LIMIT },
  ]);
} finally {
  await access.close();
  fsPromises.open = open;
  syncBuiltinESMExports();
}
console.log('node-file-large-read.test: ok');
