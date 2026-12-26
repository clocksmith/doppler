import assert from 'node:assert/strict';
import { installNodeFileFetchShim } from '../../src/tooling/node-file-fetch.js';

installNodeFileFetchShim();

const {
  DEFAULT_FINITENESS_ABS_THRESHOLD,
  resolveFinitenessAbsThreshold,
} = await import('../../src/gpu/kernels/check-finiteness.js');

assert.equal(resolveFinitenessAbsThreshold(undefined), DEFAULT_FINITENESS_ABS_THRESHOLD);
assert.equal(resolveFinitenessAbsThreshold(50000), 50000);
assert.equal(resolveFinitenessAbsThreshold(-1), DEFAULT_FINITENESS_ABS_THRESHOLD);

console.log('finiteness-overflow-gate.test: ok');
