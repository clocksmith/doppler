import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { compareChunkRow, locateLookupSource, runBoatLookup, runChunkComparison } from '../../tools/inkling-chunk-comparison.js';
import { checkSpans, validateExperimentFlags } from '../../tools/inkling-verification-benchmark.js';

const flags = { 'device-budget-gib': 24, 'guard-gtt-gib': 12, 'guard-ram-gib': 32,
  'watch-gpu-pid': 12, 'run-index': 0, 'prefill-chunk': 1, corpus: 'numbers1000' };
validateExperimentFlags('chunk-oracle', flags);
assert.throws(() => validateExperimentFlags('chunk-parity', flags));
validateExperimentFlags('chunk-parity', { ...flags, 'prefill-chunk': 256, reference: 'frozen.jsonl' });
assert.throws(() => validateExperimentFlags('chunk-oracle', { ...flags, reference: 'incorrect.jsonl' }));
assert.throws(() => validateExperimentFlags('chunk-parity', { ...flags, 'prefill-chunk': 32, reference: 'width1' }));

const distant = [1, 2, 3, 4, 9, 8, ...Array(1024).fill(6), 1, 2, 3, 4];
assert.equal(locateLookupSource(distant, [9, 8]).distance, 1030);
assert.throws(() => locateLookupSource(distant, [9, 7]));
assert.equal(locateLookupSource([1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 0, 1, 2, 3, 4], [0]).sourceStart, 6);
const bits = compareChunkRow(Float32Array.of(-0, 1, 2.25), Float32Array.of(0, 1, 2));
assert.equal(bits.identicalBits, 1);
assert.equal(bits.outside, 1);
assert.equal(bits.maxAbs, 0.25);
assert.throws(() => compareChunkRow(Float32Array.of(Infinity), Float32Array.of(1)));

const dir = mkdtempSync(join(tmpdir(), 'inkling-chunk-test-'));
try {
  const b = Array(1000).fill(1), nums = Array(1000).fill(2);
  const hashJson = ids => ids.length === 900 ? '3922c6771defb373c1ff5602aee59ca1a7243c085b25be8919dd546341886427'
    : ids === nums ? 'dbc0e2825d3db47ab53628335a7e005693f24236530aa91bf3be3666af8eb4ad'
    : createHash('sha256').update(JSON.stringify(ids)).digest('hex');
  const root = { boats: [b.slice(0, 900), b], longIds: nums, corpus: 'numbers1000', hashJson,
    setMode() {}, checkHost() {}, guarded: fn => fn, memory: () => ({}), watch: () => 0n,
    greedy: { suppressTokenIds: [3] }, commit: 'abc', manifestHash: 'def', runIndex: 2 };
  const helpers = { checkSpans, watchResult: () => ({ overlap: false, watchGpuNs: 0 }), replaceMethod(obj, key, fn) {
    const old = obj[key]; obj[key] = fn; return () => { obj[key] = old; };
  } };
  const sample = (row, history, opts) => {
    const token = row[2] > row[1] ? 2 : 1;
    opts.onLogits(row.slice(), { tokenId: token });
    return token;
  };
  const generator = { _sampleNextTokenFromLogits: sample };
  let chunk = 1, diverge = false;
  const pipeline = { generator, modelConfig: { vocabSize: 4, slidingWindow: 1024 }, reset() {},
    async generateTokenIds(_, opts) {
      assert.equal(opts.maxTokens, 96);
      assert.equal(opts.speculation, null);
      for (let start = 0; start < nums.length; start += chunk) {
        opts._onAfterLoopSlotKVWrite({ stateSlotId: 0 }, { startPos: start, numTokens: Math.min(chunk, nums.length - start) });
      }
      const out = [];
      for (let i = 0; i < opts.maxTokens; i++) {
        const row = Float32Array.of(0, 2, diverge && (i === 0 || out.at(-1) === 2) ? 2.01 : 0, -1);
        out.push(generator._sampleNextTokenFromLogits(row, out, opts));
        opts.onToken(out.at(-1));
      }
      return { tokenIds: out, inputTokenIds: opts.inputIds, stats: { loopRollbackMode: 'delta', speculationAttempts: 0, prefillTimeMs: 1 } };
    } };
  const reference = join(dir, 'oracle.jsonl'), records = [];
  const setup = { type: 'setup', mode: 'chunk-oracle', prefillChunk: 1, dirty: false, commit: root.commit,
    manifestHash: root.manifestHash, guards: { gttGiB: 12, ramGiB: 32 }, deviceBudgetBytes: 24 * 1024 ** 3 };
  const ctx = { ...root, pipeline, record: row => records.push(row), receiptPath: reference, mode: 'chunk-oracle', prefillChunk: 1 };
  await runChunkComparison(ctx, helpers);
  writeFileSync(reference, [setup, ...records, { type: 'experiment-complete', pass: true }, { type: 'teardown' }].map(x => JSON.stringify(x)).join('\n'));
  chunk = 64;
  Object.assign(ctx, { mode: 'chunk-parity', prefillChunk: chunk, reference, receiptPath: join(dir, 'match.jsonl') });
  await runChunkComparison(ctx, helpers);
  assert(records.at(-1).pass && records.at(-1).steps.every(s => s.identicalBits === 4));
  diverge = true;
  ctx.receiptPath = join(dir, 'different.jsonl');
  await assert.rejects(runChunkComparison(ctx, helpers), /qualification failed/);
  const failed = records.at(-1);
  assert.equal(failed.firstDifferentOutput, 0);
  assert.equal(failed.matchedHistory, 'oracle-history');
  assert.equal(failed.steps[0].greedyToken, 2);
  assert.equal(failed.steps[1].greedyToken, 1);
  assert.equal(failed.steps[1].maxAbs, 0);
  assert.equal(generator._sampleNextTokenFromLogits, sample);
  const raw = reference + '.natural.f32';
  const corrupt = readFileSync(raw); corrupt[0] ^= 1; writeFileSync(raw, corrupt);
  await assert.rejects(runChunkComparison(ctx, helpers), /Expected values to be strictly equal/);
  const pairs = [];
  await runBoatLookup({ ...root, pipeline, record: r => pairs.push(r) }, async (_, workload, ids, width, rollback, phase, pos, length) => {
    assert.equal(length, 96);
    return { tokenIds: Array(length).fill(0), passes: [], accepted: 0, attempts: 0, overlap: false, totalMs: 1,
      requestWallMsPerOutputToken: 1 / 96, decodeWallMsPerOutputToken: 1 / 95, decodeMsPerAcceptedDraft: null };
  });
  const measured = pairs.filter(row => row.type === 'lookup-pair' && row.phase === 'measured');
  assert.equal(measured.length, 6);
  assert(measured.every(r => r.tokensPass && r.eligibleForTiming && r.accepted === 0));
} finally { rmSync(dir, { recursive: true, force: true }); }
console.log('inkling-chunk-comparison tests passed');
