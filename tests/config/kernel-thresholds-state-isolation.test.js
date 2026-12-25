import assert from 'node:assert/strict';

import {
  DEFAULT_KERNEL_THRESHOLDS,
  getKernelThresholds,
  getKernelThresholdSnapshot,
  resetKernelThresholds,
  setKernelThresholds,
} from '../../src/config/schema/index.js';

resetKernelThresholds();

{
  const snapshot = getKernelThresholds();
  snapshot.attention.chunkedMaxKVLen = 123;

  const freshSnapshot = getKernelThresholds();
  assert.equal(freshSnapshot.attention.chunkedMaxKVLen, DEFAULT_KERNEL_THRESHOLDS.attention.chunkedMaxKVLen);
}

{
  const before = getKernelThresholdSnapshot();
  assert.equal(getKernelThresholdSnapshot(), before);
  assert.throws(() => { before.attention.chunkedMaxKVLen = 1; }, TypeError);
  const attention = { chunkedMaxKVLen: 32 };
  setKernelThresholds({ attention });
  attention.chunkedMaxKVLen = 999;
  const after = getKernelThresholdSnapshot();
  assert.notEqual(after, before);
  assert.equal(after.attention.chunkedMaxKVLen, 32);
  assert.equal(before.attention.chunkedMaxKVLen, DEFAULT_KERNEL_THRESHOLDS.attention.chunkedMaxKVLen);
  const copy = getKernelThresholds();
  copy.attention.chunkedMaxKVLen = 777;
  assert.equal(after.attention.chunkedMaxKVLen, 32);
  resetKernelThresholds();
  assert.equal(after.attention.chunkedMaxKVLen, 32);
  assert.deepEqual(getKernelThresholdSnapshot(), DEFAULT_KERNEL_THRESHOLDS);
}

{
  setKernelThresholds({
    attention: {
      chunkedMaxKVLen: 4097,
    },
  });
  assert.equal(getKernelThresholds().attention.chunkedMaxKVLen, 4097);

  resetKernelThresholds();
  assert.equal(
    getKernelThresholds().attention.chunkedMaxKVLen,
    DEFAULT_KERNEL_THRESHOLDS.attention.chunkedMaxKVLen
  );
}

console.log('kernel-thresholds-state-isolation.test: ok');
