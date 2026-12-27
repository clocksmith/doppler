import assert from 'node:assert/strict';

import { createDopplerConfig } from "../../src/config/schema/runtime/doppler.schema.js";
import { resolveAutomaticIdleBytes } from "../../src/config/schema/runtime/buffer-pool.schema.js";
import { GB, KB } from "../../src/config/schema/runtime/units.schema.js";

const defaults = createDopplerConfig().runtime.shared.bufferPool;

assert.equal(defaults.limits.maxIdleBytes, null, 'the idle limit is automatic unless a caller sets one');
assert.deepEqual([256 * KB * KB, 2 * GB, 3 * GB, 4 * GB, 16 * GB, undefined].map(size => resolveAutomaticIdleBytes(size)),
  [GB, GB, 1.5 * GB, 2 * GB, 2 * GB, 2 * GB]);
assert.equal(defaults.budget.maxTotalBytes, 0, 'idle retention must not impose a hard working-set cap');
assert.equal(defaults.budget.hardFailOnBudgetExceeded, true, 'budget overruns must fail closed by default');

const overrideRuntime = createDopplerConfig({
  runtime: {
    shared: {
      bufferPool: {
        limits: { maxIdleBytes: 1024 },
        bucket: {
          largeBufferStepBytes: 128 * KB,
        },
        budget: {
          maxTotalBytes: 1234,
        },
      },
    },
  },
}).runtime;

assert.deepEqual(
  overrideRuntime.shared.bufferPool.limits,
  { ...defaults.limits, maxIdleBytes: 1024 },
  'an idle limit override keeps both buffer count limits'
);
assert.deepEqual(
  overrideRuntime.shared.bufferPool.bucket,
  { ...defaults.bucket, largeBufferStepBytes: 128 * KB },
  'a partial bucket override must keep every other bucket default'
);
assert.deepEqual(
  overrideRuntime.shared.bufferPool.budget,
  { ...defaults.budget, maxTotalBytes: 1234 },
  'a partial budget override must keep every other budget default'
);

console.log('buffer-pool-defaults-contract.test: ok');
