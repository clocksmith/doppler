import assert from 'node:assert/strict';

import { isProviderUnavailableError } from '../helpers/provider-unavailable.js';

for (const message of [
  'TypeError: device.createShaderModule is not a function',
  new TypeError('createShaderModule is not a function'),
  new ReferenceError('GPUBuffer is not defined'),
]) {
  assert.equal(isProviderUnavailableError(message), true, String(message));
}

// Product errors after a working device was probed. A test that meets one must fail.
for (const message of [
  'Checkpoint mismatch on fields: modelHash',
  'ul-stage1 produced no metrics',
  'createShaderModule failed: validation error',
  'Failed to load shader "adam.wgsl"',
  'TypeError: fetch failed',
  'writeBuffer requires a GPUBuffer',
  'artifact hash mismatch',
  '', null, undefined,
]) {
  assert.equal(isProviderUnavailableError(message), false, String(message));
}

console.log('provider-unavailable.test: ok');
