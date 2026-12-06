import assert from 'node:assert/strict';
import { profileDecodeRequest } from '../../tools/inkling-decode-profile.js';

async function measure({ opCounts, failCapacity = false, broken = false }) {
  const stats = { singleTokenRecordMs: 0, singleTokenSubmitWaitMs: 0, singleTokenLogitsMs: 0,
    singleTokenReadbackWaitMs: 0, singleTokenOrchestrationMs: 0 };
  const calls = [], retries = [];
  const recorder = { label: 'decode', getStats() { return { opCount: this.opCount }; }, async submitAndWait() {} };
  let index = 0, resets = 0;
  const generator = { _state: { currentSeqLen: 0, stats },
    async _decodeStepToLogits(_, opts) {
      recorder.opCount = opCounts[index++];
      calls.push(opts.profile);
      await recorder.submitAndWait();
      if (opts.profile && (broken || failCapacity)) {
        throw new Error(broken ? 'Injected model failure' : 'Timestamp query capacity did not cover every compute pass.');
      }
      stats.singleTokenRecordMs += 0.125;
      this._state.currentSeqLen++;
    } };
  const originals = [generator._decodeStepToLogits, recorder.submitAndWait];
  const run = async () => {
    const options = { profile: false };
    // Prompt is a separate recorder; its dispatch count cannot consume the decode budget.
    await recorder.submitAndWait.call({ label: 'prefill', getStats() { throw new Error('input profiled'); } });
    for (let i = 0; i < opCounts.length; i++) await generator._decodeStepToLogits([i], options);
    assert.equal(options.profile, false, 'No mutation of resolved request options');
    return { tokens: [1, 2, 3] };
  };
  try {
    const result = await profileDecodeRequest({ generator, recorderPrototype: recorder,
      timestampQueries: true, queryCapacity: 4096, recordRetry: cause => retries.push(cause),
      reset: () => { index = 0; generator._state.currentSeqLen = 0; resets++; } }, run);
    return { ...result, calls, retries, resets };
  } finally {
    assert.equal(generator._decodeStepToLogits, originals[0]);
    assert.equal(recorder.submitAndWait, originals[1]);
  }
}
const within = await measure({ opCounts: [2048, 2048, 2048] });
assert.deepEqual(within.calls, [false, true, false]);
assert.equal(within.diagnostic.hostSteps[1].maxRequiredQueries, 4096);
assert.equal(within.diagnostic.hostSteps[0].hostPhasesMs.singleTokenRecordMs, 0.125);
const above = await measure({ opCounts: [2049, 2049, 2049] });
assert.deepEqual(above.calls, [false, false, false]);
assert.equal(above.diagnostic.hostSteps[1].maxRequiredQueries, 4098);
assert.equal(above.resets, 0);
const growing = await measure({ opCounts: [2048, 2049, 2049], failCapacity: true });
assert.deepEqual(growing.calls, [false, true, false, false, false]);
assert.equal(growing.resets, 1);
assert.equal(growing.diagnostic.hostSteps.length, 3);
assert.equal(growing.retries[0].opsByRecorder[0], 2049);
await assert.rejects(measure({ opCounts: [1, 1], broken: true }), /Injected model failure/);
console.log('inkling-decode-profile tests passed');
