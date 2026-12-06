import assert from 'node:assert/strict';
import { checkSpans, decodeProfile, runInklingExperiment, scoreDecode, traceTargetPasses, validateExperimentFlags } from '../../tools/inkling-verification-benchmark.js';

const flags = { 'device-budget-gib': 24, 'guard-gtt-gib': 12, 'guard-ram-gib': 32,
  'watch-gpu-pid': 1234, 'run-index': 0, 'prefill-chunk': 64 };
for (const mode of ['verify-correctness', 'verify-timing', 'prefill-only', 'decode-profile']) {
  validateExperimentFlags(mode, flags);
  for (const key of Object.keys(flags)) {
    const missing = { ...flags };
    delete missing[key];
    assert.throws(() => validateExperimentFlags(mode, missing));
  }
}
validateExperimentFlags('prefill-only', { ...flags, 'prefill-chunk': 256 });
assert.throws(() => validateExperimentFlags('verify-timing', { ...flags, 'prefill-chunk': 256 }));
checkSpans([[0, 64], [64, 36]], 100, 64);
assert.throws(() => checkSpans([[0, 32], [32, 32], [64, 36]], 100, 64));

const pool = Object.create({ async readBufferSlice(_, start, size) { return new ArrayBuffer(size); } });
const generator = Object.create({
  async _prefill(ids, opts) {
    const rows = opts._returnAllLogits ? ids.length : 1;
    const result = await pool.readBufferSlice({}, 0, rows * 4 * this._state.modelConfig.vocabSize);
    return new Float32Array(result);
  },
});
generator._state = { currentSeqLen: 13, modelConfig: { vocabSize: 32 } };
const { passes } = await traceTargetPasses(generator, pool, async () => {
  await generator._prefill([9, 2, 3], { _returnAllLogits: true });
  await generator._prefill([9, 2], {});
});
assert.equal(passes[0].targetRows, 3);
assert.equal(passes[0].reads[0].bytes, 384);
assert.equal(passes[0].replay.readoutBytes, 128);
const row = { passes, width: 2, promptTokens: 13, tokenIds: [9, 2, 5, 1], attempts: 2, accepted: 1,
  totalMs: 100, ttftMs: 40, decodeWallMs: 60 };
assert.deepEqual(scoreDecode(row), { decodeMsPerAcceptedDraft: 60, usefulDecodeTokensPerSecond: 50, requestTokensPerSecond: 40 });
const noDraft = { ...row, width: 1, passes: [], attempts: 0, accepted: 0 };
assert.equal(scoreDecode(noDraft).decodeMsPerAcceptedDraft, null);
assert.throws(() => scoreDecode({ ...noDraft, attempts: 1, accepted: 1 }), /actual target rows/);
assert.throws(() => scoreDecode({ ...row, accepted: 2 }), /emitted tokens/);
for (const invalid of [0, NaN, Infinity, -Infinity]) {
  assert.throws(() => scoreDecode({ ...row, decodeWallMs: invalid }), /finite positive/);
}
await assert.rejects(traceTargetPasses(generator, pool, () => generator._prefill([9], { _returnAllLogits: true })), /real proposal/);
assert(!Object.hasOwn(pool, 'readBufferSlice'));
assert(!Object.hasOwn(generator, '_prefill'));

// Drive the non-hardware workloads through their real entry points and assert a broken span fails.
const timestamped = { decodeProfileSteps: [{ step: 1, recorderStats: { profile: {
  status: 'complete', measuredPasses: 1, unmeasuredPasses: 0 } }, timings: { attention: 3.5 } }], gpuTimeDecodeMs: 3.5 };
assert.equal(decodeProfile(timestamped, true).steps[0].byLabelMs.attention, 3.5);
assert.equal(decodeProfile(timestamped, false).gpuTimeDecodeMs, null);
assert.equal(decodeProfile({ gpuTimeDecodeMs: 0 }, true).gpuTimeDecodeMs, null);
assert.throws(() => decodeProfile({ ...timestamped, gpuTimeDecodeMs: NaN }, true));

const stepCounters = { singleTokenRecordMs: 0, singleTokenSubmitWaitMs: 0, singleTokenLogitsMs: 0,
  singleTokenReadbackWaitMs: 0, singleTokenOrchestrationMs: 0 };
generator._state.stats = { ...stepCounters };
generator._decodeStepToLogits = async () => { generator._state.stats.singleTokenSubmitWaitMs += 1; };
const rows = [], longIds = Array.from({ length: 1000 }, (_, i) => i);
let rollbacks, released = 0, spanWidth = 64;
const runtime = {
  generator, modelConfig: { vocabSize: 32 }, reset() {},
  async generateTokenIds(_, opts) {
    assert.equal(opts.speculation, null);
    assert.equal(opts.profile, false);
    const ids = Array.from({ length: opts.maxTokens }, (_, i) => i);
    for (const id of ids) {
      if (id > 0) await generator._decodeStepToLogits([id], opts);
      opts.onToken(id);
    }
    return { tokenIds: ids, inputTokenIds: [...opts.inputIds], stats: { ...generator._state.stats,
      loopRollbackMode: rollbacks, speculationAttempts: 0, speculationAccepted: 0 } };
  },
  async prefillWithLogits(_, opts) {
    for (let i = 0; i < opts.inputIds.length; i += spanWidth) {
      opts._onAfterLoopSlotKVWrite({ stateSlotId: 0 }, { startPos: i, numTokens: Math.min(spanWidth, opts.inputIds.length - i) });
    }
    return { logits: new Float32Array(32), tokens: [...opts.inputIds], seqLen: opts.inputIds.length,
      phase: { prefillMs: 0.5 }, cache: { destroy() { released++; } } };
  },
};
const ctx = { runIndex: 1, prefillChunk: 64, pool, pipeline: runtime, greedy: {}, timestampQueries: false,
  checkHost() {}, watch: () => 0n, memory: () => ({}), guarded: fn => fn, record: row => rows.push(row),
  hashJson: value => String(value.length), setMode: mode => { rollbacks = mode; }, longIds, shortIds: [8, 7, 5] };
await runInklingExperiment({ ...ctx, mode: 'decode-profile' });
const requests = rows.filter(row => row.type === 'decode-request');
assert.deepEqual(requests.map(({ phase, workload }) => [phase, workload]),
  [['warmup', '1000'], ['measured', '1000'], ['warmup', 'short'], ['measured', 'short']]);
assert(requests.every(row => row.decodeMsPerAcceptedDraft === null && row.passes.length === 0
  && row.profile.status === 'unavailable' && row.arrivalIntervalsMs.length === 31));
await runInklingExperiment({ ...ctx, mode: 'prefill-only' });
assert.equal(rows.filter(row => row.type === 'prefill-request').length, 2);
assert.equal(released, 2);
spanWidth = 32;
await assert.rejects(runInklingExperiment({ ...ctx, mode: 'prefill-only' }), /Observed prefill chunks/);
assert.equal(released, 3);
console.log('inkling-verification-benchmark tests passed');
