import assert from 'node:assert/strict';

import { maxAbsDiff } from '../helpers/max-abs-diff.js';

assert.deepEqual(maxAbsDiff([1, 2, 3], [1, 2.5, 3.25]), { value: 0.5, index: 1 });
assert.deepEqual(maxAbsDiff([1, 2], [1, 2]), { value: 0, index: -1 });
assert.deepEqual(maxAbsDiff([Infinity, 1], [Infinity, 1]), { value: 0, index: -1 }, 'matching infinities are equal');
for (const [expected, actual] of [
  [[1, 2, 3], [NaN, NaN, NaN]],
  [[1, 2, 3], [1, NaN, 3]],
  [[NaN, 1], [0, 1]],
  [[NaN], [NaN]],
  [[Infinity], [5]],
  [[1], [-Infinity]],
  [[Infinity], [-Infinity]],
]) {
  assert.throws(() => maxAbsDiff(Float32Array.from(expected), Float32Array.from(actual), 'logits'),
    /logits: non-finite difference at index/, `${expected} against ${actual}`);
}
assert.throws(() => maxAbsDiff([], []), /nothing to compare/);
assert.throws(() => maxAbsDiff([1], [1, 2]), /length mismatch/);

console.log('max-abs-diff.test: ok');
