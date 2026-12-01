import assert from 'node:assert/strict';

// Largest absolute difference and its index (-1 when every value matches). Equal values,
// including matching infinities, differ by 0. NaN or a lone infinity throws, because a
// `diff > max` comparison would drop it and report agreement.
export function maxAbsDiff(expected, actual, label = 'values') {
  assert.equal(actual.length, expected.length, `${label}: length mismatch`);
  assert.ok(expected.length > 0, `${label}: nothing to compare`);
  let value = 0;
  let index = -1;
  for (let i = 0; i < expected.length; i += 1) {
    if (expected[i] === actual[i]) continue;
    const diff = Math.abs(expected[i] - actual[i]);
    assert.ok(Number.isFinite(diff), `${label}: non-finite difference at index ${i} (${expected[i]} against ${actual[i]})`);
    if (diff > value) {
      value = diff;
      index = i;
    }
  }
  return { value, index };
}
