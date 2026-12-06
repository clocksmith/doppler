import assert from 'node:assert/strict';
import { compareLogits, compareState, observeReuse, ringTransition } from '../../tools/inkling-acceptance-benchmark.js';
import { LOOP_CONV_BUFFER_KINDS } from '../../src/inference/pipelines/text/loop/loop-session.js';

const logits = Float32Array.of(5, 7, -1);
assert.deepEqual(compareLogits(logits, logits.slice()), { entries: 3, changed: 0, maxAbs: 0, rmse: 0 });
assert.equal(compareLogits(logits, Float32Array.of(5, 6, 1)).changed, 2);
assert.throws(() => compareLogits(Float32Array.of(NaN), Float32Array.of(0)), /Nonfinite/);
const snapshot = { sha256: 'abc', bytes: 128, kvSeqLen: 1023, bufferDigests: { 'slot.0.keys': 'a', 'conv.kConv': 'b' } };
const changed = { ...snapshot, sha256: 'def', bufferDigests: { ...snapshot.bufferDigests, 'conv.kConv': 'z' } };
assert.deepEqual(compareState(snapshot, changed).changedBuffers, ['conv.kConv']);
assert.equal(compareState(snapshot, { ...snapshot, kvSeqLen: 1022 }).sameMetadata, false);

const shared = {}, discarded = {}, live = {}, shadowBuffers = {};
for (const kind of LOOP_CONV_BUFFER_KINDS) { live[kind] = {}; shadowBuffers[kind] = {}; }
const pool = { acquire(_, __, label) { return label === 'other' ? discarded : shared; } };
const state = { loopSession: { getBuffer: k => live[k], shadowBuffers, decodeBufferReserve: [] },
  kvCache: { _journalBuffer: { size: 128 }, _journalWindow: { start: 1022, end: 1026 } } };
const original = pool.acquire;
const replace = (object, key, fn) => {
  const prev = object[key]; object[key] = fn;
  return () => { object[key] = prev; };
};
const trace = observeReuse({ pool, pipeline: { generator: { _state: state } } }, replace);
for (const [phase, rows, label] of [['target', 4, 'k'], ['replay', 1, 'v'], ['next', 1, 'other']]) {
  trace.start(phase);
  pool.acquire(16, undefined, label);
  trace.onSlot({ stateSlotId: 0 }, { startPos: 1022, numTokens: rows });
  trace.stop();
}
const evidence = trace.evidence();
assert.deepEqual(evidence.generalPool.map(x => x.shared), [1, 0, 0]);
assert.deepEqual(evidence.slots.map(s => s.rows), [4, 1, 1]);
assert.deepEqual(evidence.slots[0].convShadowIds, evidence.slots[2].convShadowIds);
assert.equal(evidence.slots[0].journalId, evidence.slots[2].journalId);
assert(evidence.slots.every(s => s.decodeBindCachePresent === false));
trace.close();
assert.equal(pool.acquire, original);
const pre = [{ k: 'old0' }, { k: 'old1' }], committed = [{ k: 'new0' }, { k: 'old1' }];
const next = [committed[0], { k: 'new1' }];
const clean = [{ k: 'numerically different new0' }, pre[1]];
assert.equal(ringTransition(3, pre, committed, next, clean, [clean[0], { k: 'different new1' }]).pass, true);
assert.equal(ringTransition(3, pre, [committed[0], { k: 'bad restore' }], next, clean, next).pass, false);
assert.equal(ringTransition(3, pre, committed, [{ k: 'changed skipped row' }, next[1]], clean, next).pass, false);
// One accepted draft + carry commits positions 1022,1023. The next input at 1024
// replaces row 0; row 1 must still be bit-identical to clean sequential state.
const twoInputs = ringTransition(2, pre, pre, committed, pre, clean);
assert.equal(twoInputs.name, 'two-input-commit-next-writes-row-zero');
assert.equal(twoInputs.pass, true);
assert.equal(ringTransition(2, pre, committed, committed, pre, clean).pass, false);
assert.equal(ringTransition(2, pre, pre, [committed[0], { k: 'too early' }], pre, clean).pass, false);
assert.equal(ringTransition(2, pre, pre, pre, pre, clean).pass, false);
console.log('inkling-acceptance-benchmark tests passed');
