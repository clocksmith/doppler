import assert from 'node:assert/strict';
import { deepFreeze, deepFreezeAll } from '../../src/formats/deep-freeze.js';
import { bytesToHex } from '../../src/formats/hex.js';
import {
  finiteNumberOr, floorPositiveInteger, parseFiniteNumber, parsePositiveInteger,
  requireNonEmptyString, requirePlainObject, requirePositiveInteger, requireText,
} from '../../src/formats/require-value.js';
import { stringifiedTextOrNull, trimmedText, trimmedTextOrNull } from '../../src/formats/text-value.js';
import { writeBufferInChunks } from '../../src/gpu/chunked-upload.js';

// Similar names, different rules: each caller depends on its own.
assert.equal(requireNonEmptyString(' a ', 'x'), ' a ', 'keeps the spaces');
assert.equal(requireText(' a ', 'x'), 'a', 'trims');
assert.throws(() => requireNonEmptyString('  ', 'x'), /^Error: x must be a non-empty string\.$/);
assert.throws(() => requireText(null, 'x'), /^Error: x is required\.$/);
assert.throws(() => requirePlainObject([], 'x'), /^Error: x must be an object\.$/);

assert.throws(() => requirePositiveInteger('2', 'x'), /^Error: x must be a positive integer\.$/);
assert.equal(parsePositiveInteger('2', 'x'), 2);
assert.throws(() => parsePositiveInteger(2.5, 'x'), /positive integer/);
assert.equal(floorPositiveInteger(2.5, 'x'), 2);
assert.throws(() => floorPositiveInteger(0.5, 'x'), /positive integer/);
assert.equal(parseFiniteNumber('1.5', 'x'), 1.5);
assert.throws(() => parseFiniteNumber('a', 'x'), /^Error: x must be finite\.$/);
assert.equal(finiteNumberOr('a', 7), 7);

assert.equal(trimmedText(3), '');
assert.equal(trimmedTextOrNull(' '), null);
assert.equal(stringifiedTextOrNull(3), '3');
assert.equal(bytesToHex(new Uint8Array([0, 10, 255])), '000aff');

const shallow = Object.freeze({ inner: { value: 1 } });
assert.equal(Object.isFrozen(deepFreeze(shallow).inner), false, 'stops at a frozen value');
assert.equal(Object.isFrozen(deepFreezeAll(shallow).inner), true, 'goes into a frozen value');
const loop = { name: 'loop' };
loop.self = loop;
assert.equal(Object.isFrozen(deepFreezeAll(loop)), true);

const writes = [];
const chunk = 64 * 1024 * 1024;
writeBufferInChunks({ writeBuffer: (_buffer, at, _bytes, from, size) => writes.push([at, from, size]) }, {}, { byteLength: chunk + 5 });
assert.deepEqual(writes, [[0, 0, chunk], [chunk, chunk, 5]], 'every byte is written once');

console.log('shared-value-helpers.test: ok');
