import assert from 'node:assert/strict';

import { DEFAULT_KERNEL_PATH_POLICY } from '../../src/config/merge/kernel-path-policy.js';
import {
  getActiveKernelPathPolicy,
  resolveUniqueLayerStep,
  setActiveKernelPath,
} from '../../src/config/kernel-path-loader.js';
import { computeRatePerSecond } from '../../src/debug/stats.js';
import { installNodeFileFetchShim } from '../../src/tooling/node-file-fetch.js';
import { loadRuntimeProfile } from '../../src/tooling/browser-harness/runtime-config.js';
import { buildDiffusionPerformanceArtifact } from '../../src/tooling/browser-harness/diffusion-performance.js';

installNodeFileFetchShim();

// 1. Deprecated profile alias inherits from its replacement without duplicating runtime payload.
{
  const alias = await loadRuntimeProfile('profiles/gemma4-12b-rdrr-safe-b4');
  const replacement = await loadRuntimeProfile('profiles/gemma4-12b-rdrr-safe-single');
  assert.deepEqual(
    alias.runtime,
    replacement.runtime,
    'profiles/gemma4-12b-rdrr-safe-b4 must resolve to the exact runtime config of its single owner'
  );
}

// 2. Active kernel-path policy default shares DEFAULT_KERNEL_PATH_POLICY as its single owner.
{
  setActiveKernelPath(null);
  const policy = getActiveKernelPathPolicy();
  assert.equal(policy.mode, DEFAULT_KERNEL_PATH_POLICY.mode);
  assert.deepEqual(policy.sourceScope, DEFAULT_KERNEL_PATH_POLICY.sourceScope);
  assert.equal(policy.onIncompatible, DEFAULT_KERNEL_PATH_POLICY.onIncompatible);
}

// 3. Unique layer-step kernel lookup contract: absent, unique, and duplicate step handling.
{
  const fakePath = {
    id: 'test-unique-step',
    decode: {
      steps: [
        { op: 'linear_norm_ab', kernel: 'linear_norm_ab.wgsl', entry: 'main' },
        { op: 'dup_op', kernel: 'a.wgsl', entry: 'main' },
        { op: 'dup_op', kernel: 'b.wgsl', entry: 'main' },
      ],
    },
  };
  const missing = resolveUniqueLayerStep(fakePath, 0, 'decode', 'missing_op');
  assert.deepEqual(missing, { present: false, step: null, config: null });

  const duplicate = resolveUniqueLayerStep(fakePath, 0, 'decode', 'dup_op');
  assert.equal(duplicate.present, true);
  assert.equal(duplicate.step, null);
  assert.equal(duplicate.config, null);

  const unique = resolveUniqueLayerStep(fakePath, 0, 'decode', 'linear_norm_ab');
  assert.equal(unique.present, true);
  assert.equal(unique.step?.op, 'linear_norm_ab');
}

// 4. Guarded tokens/sec rate calculation never returns Infinity or NaN on zero/non-finite inputs.
{
  assert.equal(computeRatePerSecond(10, 0), 0);
  assert.equal(computeRatePerSecond(10, -5), 0);
  assert.equal(computeRatePerSecond(0, 100), 0);
  assert.equal(computeRatePerSecond(Number.NaN, 100), 0);
  assert.equal(computeRatePerSecond(10, Number.NaN), 0);
  assert.equal(computeRatePerSecond(10, Number.POSITIVE_INFINITY), 0);
  assert.equal(computeRatePerSecond(50, 250), 200);

  const perf = buildDiffusionPerformanceArtifact({
    warmupRuns: 1,
    timedRuns: 1,
    width: 64,
    height: 64,
    steps: 4,
    guidanceScale: 1,
    avgPrefillTokens: 16,
    avgDecodeTokens: 4,
    cpuStats: { prefillMs: { median: 0 }, denoiseMs: { median: 0 }, vaeMs: { median: 0 }, totalMs: { median: 0 } },
    gpuStats: {},
  });
  assert.equal(perf.throughput.decodeStepsPerSec, 0);
  assert.equal(perf.throughput.decodeTokensPerSec, 0);
  assert.equal(perf.throughput.prefillTokensPerSec, 0);
}

console.log('single-owner-cleanup-regression.test: ok');
