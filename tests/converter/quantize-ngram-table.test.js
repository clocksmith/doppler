import assert from 'node:assert/strict';
import { float32ToHalfBits, quantizeBf16RowsToQ40 } from '../../tools/quantize-ngram-table.js';

const halfToNumber = (bits) => {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 31;
  const mantissa = bits & 1023;
  return exponent === 0 ? sign * mantissa * 2 ** -24 : sign * (1 + mantissa / 1024) * 2 ** (exponent - 15);
};

// Every finite half survives, and a value between two halves goes to the nearer one, ties to the even one.
for (let bits = 0; bits < 0x7c00; bits++) {
  const value = halfToNumber(bits);
  assert.equal(float32ToHalfBits(value), bits);
  assert.equal(float32ToHalfBits(-value) & 0x7fff, bits);
  if (bits + 1 < 0x7c00) assert.equal(float32ToHalfBits((value + halfToNumber(bits + 1)) / 2), bits + (bits & 1));
}
assert.throws(() => float32ToHalfBits(70000), /outside the Q4_0 scale range/);
assert.throws(() => float32ToHalfBits(NaN), /not finite/);

const bf16 = (values) => {
  const bits = new Uint32Array(new Float32Array(values).buffer);
  return new Uint8Array(Uint16Array.from(bits, (word) => word >>> 16).buffer);
};
const decode = (packed) => {
  const values = [];
  for (let at = 0; at < packed.length; at += 18) {
    const scale = halfToNumber(packed[at] | (packed[at + 1] << 8));
    const codes = [...packed.subarray(at + 2, at + 18)];
    values.push(...codes.map((byte) => ((byte & 15) - 8) * scale), ...codes.map((byte) => ((byte >> 4) - 8) * scale));
  }
  return values;
};

// The extreme value of a block maps to code 0, so multiples of its eighth are exact, in order and for both signs.
const steps = Array.from({ length: 32 }, (_, index) => (index % 16) - 8);
assert.deepEqual(decode(quantizeBf16RowsToQ40(bf16(steps.map((step) => step * 0.125)))), steps.map((step) => step * 0.125));
assert.deepEqual(decode(quantizeBf16RowsToQ40(bf16(steps.map((step) => -step * 0.125)))), steps.map((step) => -step * 0.125));
// As in GGML, an all-zero block keeps a negative zero scale.
assert.deepEqual([...quantizeBf16RowsToQ40(bf16(new Array(32).fill(0)))], [0, 0x80, ...new Array(16).fill(0x88)]);

// Blocks are independent, and every value lands within half a step, or one step at the clipped end.
const wave = Array.from({ length: 128 }, (_, index) => Math.fround(Math.sin(index * 1.7) * (1 + (index >> 5))));
const source = bf16(wave);
const packed = quantizeBf16RowsToQ40(source);
assert.equal(packed.length, 72);
const stored = new Float32Array(Uint32Array.from(new Uint16Array(source.buffer), (word) => word << 16).buffer);
decode(packed).forEach((value, index) => {
  const block = [...stored.subarray(index & ~31, (index & ~31) + 32)];
  assert.ok(Math.abs(value - stored[index]) <= Math.max(...block.map(Math.abs)) / 8 * 1.001);
});
assert.deepEqual(quantizeBf16RowsToQ40(source.subarray(64, 128)), packed.subarray(18, 36));
assert.throws(() => quantizeBf16RowsToQ40(new Uint8Array(30)), /multiple of 32/);
