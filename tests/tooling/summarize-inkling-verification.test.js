import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { summarize } from '../../tools/summarize-inkling-verification.js';

const { config } = JSON.parse(readFileSync(new URL('../fixtures/inkling2-mini/official-source-metadata.json', import.meta.url)));
const rowBytes = config.text_config.unpadded_vocab_size * Float32Array.BYTES_PER_ELEMENT;
const paddedBytes = config.text_config.vocab_size * Float32Array.BYTES_PER_ELEMENT;
assert.equal(rowBytes, 800232);
assert.equal(paddedBytes, 804096);

const hash = x => createHash('sha256').update(JSON.stringify(x)).digest('hex');
const inputs = {
  short: [13, '38bb5edf9183062f4f4484b456447d643c1ef841f3fd6fe15579d1ed7ef7ee3c'],
  '1000': [1000, 'dbc0e2825d3db47ab53628335a7e005693f24236530aa91bf3be3666af8eb4ad'],
};
const tokenIds = Array.from({ length: 32 }, (_, i) => i + 1);
const output = { tokenIds, tokensSha256: hash(tokenIds), outputTokens: 32, accepted: 0, attempts: 0, passes: [] };
const counters = Object.fromEntries(['decodeRecordMs', 'decodeRecordOps', 'decodeRecordPasses', 'decodeSubmitWaitMs',
  'decodeReadbackWaitMs', 'decodeReadbackMapWaitMs', 'decodeReadbackCopyMs'].map(key => [key, 31]));
const watched = { overlap: false, watchGpuNs: 0 };
let pid = 100;
function processReceipt(mode, runIndex, chunk = 64) {
  const rows = [{ type: 'setup', mode, modelId: 'inkling-2-mini-text-bf16-af32', runIndex, processId: pid++, dirty: false,
    manifestHash: 'ddc09c8c476cdecd9959c531842907f43f02a7c7db65f2e2fe6f3b522bcead17', commit: '1'.repeat(40),
    node: 'v22.22.1', prefillChunk: chunk, deviceBudgetBytes: 24 * 1024 ** 3, guards: { gttGiB: 12, ramGiB: 32 },
    watchPid: 17, adapter: { provider: 'webgpu', vendor: 'amd', architecture: 'rdna-3', device: 'device', description: 'test' } },
  { type: 'load', durationMs: 1 }];
  for (const [workload, [promptTokens, inputSha256]] of Object.entries(inputs)) {
    const shared = { runIndex, workload, promptTokens, inputSha256, rollback: 'delta', ...watched };
    for (const phase of ['warmup', 'measured']) {
      if (mode === 'prefill-only') {
        if (workload !== '1000') continue;
        const spans = [];
        for (let pos = 0; pos < 1000; pos += chunk) spans.push([pos, Math.min(chunk, 1000 - pos)]);
        rows.push({ ...shared, type: 'prefill-request', phase, prefillChunk: chunk, spans, greedyToken: 1,
          logitsSha256: hash([3]), outputTokens: 0, wallMs: 10000 / chunk, prefillMs: 9000 / chunk, throughputTokensPerSecond: 1000000 / (9000 / chunk) });
      } else {
        const order = mode === 'decode-profile' ? [0] : [[0, 1, 2, 4], [2, 4, 0, 1], [4, 2, 1, 0]][runIndex];
        for (const [position, width] of order.entries()) rows.push({ ...shared, ...output, type: 'decode-request', phase, position, width,
          totalMs: 320, ttftMs: 10, decodeWallMs: 310, decodeMsPerAcceptedDraft: null,
          usefulDecodeTokensPerSecond: 100, requestTokensPerSecond: 100, counters: { ...counters },
          ...(mode === 'decode-profile' ? { arrivalIntervalsMs: Array(31).fill(10), profile: { timestampQuery: true,
            status: 'observed', gpuTimeDecodeMs: 4, steps: [{ step: 0, count: 1, measuredPasses: 1, byLabelMs: { attention: 4 } }] } } : {}) });
      }
    }
    if (mode === 'verify-timing') for (const width of [1, 2, 4]) for (const outcome of ['all-accepted', 'first-rejected']) {
      const accepted = outcome === 'first-rejected' ? 0 : width;
      const proposal = tokenIds.slice(1, width + 1);
      if (!accepted) proposal[0]++;
      const observed = { startPos: promptTokens, wallMs: 4, reads: [{ bytes: 4, wallMs: 1 }] };
      const pass = { ...observed, inputIds: [tokenIds[0], ...proposal], targetRows: width + 1, readoutBytes: (width + 1) * rowBytes };
      if (!accepted) pass.replay = { ...observed, inputIds: [tokenIds[0]], readoutBytes: rowBytes };
      rows.push({ ...shared, type: 'controlled-verify-cost', width, outcome, cursor: promptTokens, proposal, accepted,
        tokens: tokenIds.slice(1, accepted + 2), verifyWallMs: 12, passes: [pass] });
    }
  }
  rows.push({ type: 'experiment-complete', pass: true, mode, runIndex }, { type: 'teardown', memory: { deviceLiveBytes: 32, devicePeakBytes: 1024 } });
  return { path: [mode, chunk, runIndex].join('-'), rows };
}

const timing = [0, 1, 2].map(i => processReceipt('verify-timing', i));
const profiles = [0, 1, 2].map(i => processReceipt('decode-profile', i));
const prefill = [0, 1, 2].flatMap(i => [64, 128, 256].map(chunk => processReceipt('prefill-only', i, chunk)));
const result = summarize([...prefill, ...timing, ...profiles]);
assert.deepEqual(result.invalid, []);
assert.deepEqual(result.identityErrors, []);
const lookup = result.comparisons['verify-timing/short/2'];
assert.deepEqual(lookup.zeroAcceptedProcesses, [0, 1, 2]);
assert.equal(lookup.pooledLookupDecodeWallMsPerAcceptedDraft, null);
assert.equal(lookup.ordinaryDecodeWallMsPerOutputToken, 10);
assert.deepEqual(lookup.completedRequestMsPerEmittedToken, { ordinary: 10, lookup: 10 });
assert.equal(result.controlledCosts['short/2/all-accepted'].verifyWallMsPerAcceptedDraft, 6);
assert.equal(result.controlledCosts['short/2/first-rejected'].verifyWallMsPerAcceptedDraft, null);
assert.equal(result.comparisons['prefill-only/1000/128'].verdict, 'win');
assert.deepEqual(result.comparisons['decode-profile'].perOrdinaryDecodeStep.decodeRecordOps.short, { n: 3, median: 1 });
assert.equal(summarize(prefill.slice(0, 6)).comparisons['prefill-only/1000/128'].verdict, 'inconclusive');
assert(summarize([...timing, timing[0]]).identityErrors.length);

const damaged = (mutate, source = timing[0]) => {
  const copy = structuredClone(source);
  mutate(copy.rows);
  return summarize([copy]);
};
assert(damaged(rows => rows.pop()).invalid.length);
assert(damaged(rows => rows.splice(rows.findIndex(r => r.type === 'controlled-verify-cost'), 1)).invalid.length);
assert(damaged(rows => { rows[0].manifestHash = '0'.repeat(64); }).invalid.length);
assert(damaged(rows => { rows[2].decodeWallMs = Infinity; }).invalid.length);
assert(damaged(rows => { rows[2].decodeMsPerAcceptedDraft = 0; }).invalid.length);
assert(damaged(rows => { rows[2].watchGpuNs = 11; }).invalid.length);
const overlap = structuredClone(prefill);
Object.assign(overlap[1].rows.find(r => r.phase === 'measured'), { overlap: true, watchGpuNs: 1 });
assert.equal(summarize(overlap).comparisons['prefill-only/1000/128'].verdict, 'inconclusive');
overlap[1].rows.find(r => r.phase === 'measured').greedyToken++;
assert.equal(summarize(overlap).comparisons['prefill-only/1000/128'].verdict, 'parity-fail');

const proof = structuredClone(timing[0]);
proof.path = 'correctness';
proof.rows = proof.rows.filter(row => row.type !== 'controlled-verify-cost'
  && (row.phase !== 'warmup' || row.width === 0));
for (const row of proof.rows) {
  if (row.mode) row.mode = 'verify-correctness';
  if (row.phase === 'warmup') Object.assign(row, { phase: 'control', rollback: 'full', position: 0 });
  if (row.phase === 'measured') row.phase = 'correctness';
}
proof.rows[0].processId = pid++;
const ordinary = tokenIds.slice(0, 7), proposed = [1, 2, 4, 4];
const startPos = 1022, read = { startPos, reads: [], wallMs: 1 };
for (const rollback of ['full', 'delta']) {
  proof.rows.splice(-2, 0, { type: 'forced-rejection', rollback, runIndex: 0, cursor: 1022, window: 1024,
    pass: true, ...watched, proposed, ordinary, tokens: ordinary.slice(0, 3), continuation: ordinary.slice(3), accepted: 2,
    snapshot: { currentSeqLen: 1025, kvSeqLen: 1025, slotSeqLens: Array(48).fill(1025), bytes: 100, sha256: hash('committed') },
    passes: [{ ...read, targetRows: 5, inputIds: [0, ...proposed], readoutBytes: 5 * rowBytes,
      replay: { ...read, inputIds: [0, 1, 2], readoutBytes: rowBytes } }] });
}
assert.equal(summarize([proof]).fixedLoopCorrectness.status, 'passed');
assert(damaged(rows => { rows.find(row => row.type === 'forced-rejection').snapshot.sha256 = hash('broken'); }, proof).invalid.length);
for (const wrongSize of [rowBytes - 4, paddedBytes]) {
  assert(damaged(rows => { rows.find(row => row.type === 'forced-rejection').passes[0].readoutBytes = 5 * wrongSize; }, proof).invalid.length);
  assert(damaged(rows => { rows.find(row => row.type === 'forced-rejection').passes[0].replay.readoutBytes = wrongSize; }, proof).invalid.length);
}
console.log('Inkling offline receipt checks passed');
