import assert from 'node:assert/strict';
import test from 'node:test';

import { compareArrays, KERNEL_TOLERANCES } from './harness/tolerance.js';

const passed = (expected, actual, options) => compareArrays(
  Float32Array.from(expected), Float32Array.from(actual), options
).passed;

test('non-finite output never passes against a finite or different reference', () => {
  for (const bad of [NaN, Infinity, -Infinity]) {
    assert.equal(passed([1, 2], [1, bad]), false);
    assert.equal(passed([1, 2], [bad, bad], { rtol: 1e6, atol: 1e6 }), false);
  }
  assert.equal(passed([Infinity], [5]), false);
  assert.equal(passed([Infinity], [-Infinity]), false);
  assert.equal(passed([NaN], [NaN]), false);
  assert.equal(passed([NaN], [1]), false);
});

test('matching infinities pass and report no error', () => {
  const result = compareArrays([Infinity, -Infinity, 0], [Infinity, -Infinity, -0]);
  assert.equal(result.passed, true);
  assert.equal(result.maxError, 0);
});

test('tolerance applies at its boundary, per element', () => {
  assert.equal(passed([100], [101], { rtol: 0.01, atol: 0 }), true);
  assert.equal(passed([100], [101.5], { rtol: 0.01, atol: 0 }), false);
  assert.equal(passed([0], [0.5], { rtol: 1, atol: 0.25 }), false);
  const result = compareArrays([1, 2, 3], [1, NaN, 4]);
  assert.equal(result.mismatchCount, 2);
  assert.deepEqual(result.firstMismatches.map(({ index }) => index), [1, 2]);
  assert.equal(result.maxError, Infinity);
});

test('empty and unequal-length comparisons fail', () => {
  assert.equal(compareArrays([], []).passed, false);
  assert.equal(compareArrays([1], [1, 1]).passed, false);
});

test('every floating tolerance the suites name exists', () => {
  for (const name of ['matmul', 'matmul_f32', 'matmul_f16', 'softmax', 'residual']) {
    assert.ok(KERNEL_TOLERANCES[name]?.rtol > 0, name);
  }
});
