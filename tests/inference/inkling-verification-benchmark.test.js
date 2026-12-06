import assert from 'node:assert/strict';
import { checkSpans, scoreDecode, traceTargetPasses, validateExperimentFlags } from '../../tools/inkling-verification-benchmark.js';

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
console.log('inkling-verification-benchmark tests passed');
