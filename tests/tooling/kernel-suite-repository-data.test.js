import assert from 'node:assert/strict';
import { toSummary } from '../../src/cli/cli-output.js';
import { buildSuiteSummary } from '../../src/tooling/browser-harness/suite-summary.js';
import { kernelResultWithoutGpu } from '../fixtures/kernel-suite-without-gpu.js';

const NAME = 'linear_attention_captured_prefill_and_continuation_accuracy';
const suite = new URL('../kernels/browser/kernel-suite.js', import.meta.url).href;

// In the repository the reference data is there, so the test goes on to ask for a device.
const present = await kernelResultWithoutGpu(suite, NAME);
assert.equal(present.passed, false);
assert.equal(present.skipped, undefined);

const { fetch } = globalThis;
try {
  // Only a missing file skips the test. Any other problem with the data fails it.
  globalThis.fetch = async () => new Response('', { status: 500 });
  assert.equal((await kernelResultWithoutGpu(suite, NAME)).skipped, undefined);
  globalThis.fetch = async () => new Response('', { status: 404 });
  const absent = await kernelResultWithoutGpu(suite, NAME);
  assert.equal(absent.skipped, true);
  assert.equal(absent.passed, false);
  assert.match(absent.reason, /linear-core-refined-accuracy\.json; run this test from the Doppler repository/u);

  // The command's own summary counts it apart from passed and says why.
  const summary = toSummary(buildSuiteSummary('kernels', [{ name: 'other', passed: true }, absent], 0));
  assert.match(summary, /^kernels model=unknown passed=1 failed=0 skipped=1 duration=/u);
  assert(summary.includes(`\n  skipped ${NAME}: ${absent.reason}`));
} finally {
  globalThis.fetch = fetch;
}
assert.doesNotMatch(toSummary(buildSuiteSummary('kernels', [{ name: 'other', passed: true }], 0)), /skipped/u);
console.log('kernel-suite-repository-data.test: ok');
