import assert from 'node:assert/strict';
import { detectUnifiedMemory } from '../../src/memory/unified-detect.js';

// Browsers report the GPU through adapter.info; adapter.requestAdapterInfo() is gone.
const original = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
const limits = { maxBufferSize: 1024 ** 3, maxStorageBufferBindingSize: 1024 ** 3 };

async function detectFor(info) {
  const adapter = { info, limits, requestDevice: async () => ({ limits, destroy() {} }) };
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true, value: { platform: 'Linux', userAgent: 'Linux', gpu: { requestAdapter: async () => adapter } },
  });
  return detectUnifiedMemory();
}

try {
  const strix = await detectFor({ vendor: 'amd', architecture: 'rdna-3', device: '', description: 'Radeon 8060S (Strix Halo)' });
  assert.equal(strix.isUnified, true);
  assert.equal(strix.amd.isStrix, true);

  const apple = await detectFor({ vendor: 'apple', architecture: 'metal-3', device: '', description: 'Apple M2' });
  assert.equal(apple.isUnified, true);
  assert.equal(apple.apple.mSeriesGen, 2);

  const discrete = await detectFor({ vendor: 'nvidia', architecture: 'lovelace', device: '', description: 'RTX' });
  assert.equal(discrete.isUnified, false);

  assert.equal((await detectFor(undefined)).isUnified, false);
} finally {
  if (original) Object.defineProperty(globalThis, 'navigator', original);
  else delete globalThis.navigator;
}
console.log('unified-detect-adapter-info.test: ok');
