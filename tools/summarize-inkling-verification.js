// Offline report for the fixed-loop verification, prefill and decode-profile receipts.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { scoreDecode, checkSpans } from './inkling-verification-benchmark.js';

const manifestHash = 'ddc09c8c476cdecd9959c531842907f43f02a7c7db65f2e2fe6f3b522bcead17';
// The pinned manifest declares inference.output.vocabSize for logits and
// inference.output.embeddingVocabSize (201024) for the padded storage.
const logicalVocabSize = 200058;
const logitRowBytes = logicalVocabSize * Float32Array.BYTES_PER_ELEMENT;
const modes = ['verify-correctness', 'verify-timing', 'prefill-only', 'decode-profile'];
const inputs = {
  short: [13, '38bb5edf9183062f4f4484b456447d643c1ef841f3fd6fe15579d1ed7ef7ee3c'],
  '1000': [1000, 'dbc0e2825d3db47ab53628335a7e005693f24236530aa91bf3be3666af8eb4ad'],
};
const hashPattern = /^[a-f0-9]{64}$/;

function positive(value, field) {
  assert(Number.isFinite(value) && value > 0, `${field} must be finite and positive`);
  return value;
}

function count(value, field) {
  assert(Number.isSafeInteger(value) && value >= 0, `${field} must be a non-negative integer`);
  return value;
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  if (!sorted.length) return null;
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function one(rows, type) {
  const found = rows.filter(row => row.type === type);
  assert.equal(found.length, 1, `expected one ${type} row, found ${found.length}`);
  return found[0];
}

function validateSetup(rows) {
  const setup = one(rows, 'setup');
  assert(modes.includes(setup.mode), `unsupported receipt mode ${setup.mode}`);
  assert.equal(setup.manifestHash, manifestHash, 'manifest hash mismatch');
  assert.equal(setup.modelId, 'inkling-2-mini-text-bf16-af32', 'model ID mismatch');
  assert.match(setup.commit, /^[a-f0-9]{40}$/, 'missing commit');
  assert.equal(setup.dirty, false, 'uncommitted runtime');
  assert.match(setup.node, /^v\d+\.\d+\.\d+/, 'missing Node version');
  assert((setup.mode === 'prefill-only' ? [64, 128, 256] : [64]).includes(setup.prefillChunk), 'unexpected prefill chunk');
  assert.equal(setup.deviceBudgetBytes, 24 * 1024 ** 3, 'expected 24 GiB device budget');
  for (const key of ['provider', 'vendor', 'architecture', 'device', 'description']) {
    assert.equal(typeof setup.adapter?.[key], 'string', `missing adapter ${key}`);
    assert(setup.adapter[key].length, `empty adapter ${key}`);
  }
  assert([0, 1, 2].includes(setup.runIndex), 'unknown process run index');
  assert.deepEqual(setup.guards, { gttGiB: 12, ramGiB: 32 }, 'memory guard mismatch');
  assert(count(setup.watchPid, 'watchPid') > 0, 'missing watched GPU process');
  assert.equal(rows[0], setup, 'setup must be first');
  assert.equal(rows.at(-1), one(rows, 'teardown'), 'process did not finish teardown');
  positive(one(rows, 'load').durationMs, 'load.durationMs');
  assert(!rows.some(row => row.type === 'guard-exit'), 'memory guard interrupted the process');
  return setup;
}

function readReceipt(path) {
  const lines = readFileSync(path, 'utf8').trim().split('\n');
  return lines.map((line, i) => {
    try { return JSON.parse(line); }
    catch { throw new Error(`invalid JSON at line ${i + 1}`); }
  });
}

const profileKeys = ['decodeRecordMs', 'decodeRecordOps', 'decodeRecordPasses', 'decodeSubmitWaitMs',
  'decodeReadbackWaitMs', 'decodeReadbackMapWaitMs', 'decodeReadbackCopyMs'];
const widths = [0, 1, 2, 4];

function nonnegative(value, field) {
  assert(Number.isFinite(value) && value >= 0, `${field} must be finite and non-negative`);
}

function checkReadout(pass) {
  count(pass.startPos, 'pass startPos');
  assert(Array.isArray(pass.inputIds) && pass.inputIds.length > 0, 'missing pass input IDs');
  for (const id of pass.inputIds) count(id, 'input token');
  positive(pass.wallMs, 'pass wallMs');
  count(pass.readoutBytes, 'pass readoutBytes');
  assert(Array.isArray(pass.reads), 'missing actual read list');
  for (const read of pass.reads) {
    positive(read.bytes, 'actual read bytes');
    nonnegative(read.wallMs, 'actual read wallMs');
  }
}

function checkDecode(row, mode) {
  assert.equal(row.rollback, row.phase === 'control' ? 'full' : 'delta');
  assert.equal(row.outputTokens, 32);
  assert(Array.isArray(row.tokenIds) && row.tokenIds.length === row.outputTokens, 'incomplete output');
  for (const id of row.tokenIds) count(id, 'output token');
  assert.equal(row.tokensSha256, createHash('sha256').update(JSON.stringify(row.tokenIds)).digest('hex'), 'output hash mismatch');
  for (const key of ['decodeWallMs', 'totalMs', 'ttftMs', 'usefulDecodeTokensPerSecond', 'requestTokensPerSecond']) positive(row[key], key);
  assert(row.ttftMs <= row.totalMs && row.decodeWallMs <= row.totalMs, 'time exceeds request wall');
  count(row.accepted, 'accepted');
  count(row.attempts, 'attempts');
  assert(row.accepted <= row.attempts && row.accepted < row.outputTokens);
  assert(Math.abs(row.decodeWallMs + row.ttftMs - row.totalMs) < 1e-5, 'inconsistent decode timing boundary');
  assert(Array.isArray(row.passes), 'missing target passes');
  let previousEnd = row.promptTokens;
  for (const pass of row.passes) {
    checkReadout(pass);
    assert.equal(pass.targetRows, pass.inputIds.length, 'target row count mismatch');
    assert.equal(pass.readoutBytes, pass.targetRows * logitRowBytes, 'incomplete target logits');
    assert(pass.startPos >= previousEnd, 'overlapping target passes');
    count(pass.accepted, 'pass accepts');
    previousEnd = pass.startPos + pass.accepted + 1;
    if (pass.replay) {
      checkReadout(pass.replay);
      assert.equal(pass.replay.readoutBytes, logitRowBytes, 'incomplete replay logits');
      assert.equal(pass.replay.startPos, pass.startPos);
      assert.deepEqual(pass.replay.inputIds, pass.inputIds.slice(0, pass.replay.inputIds.length));
    }
  }
  const passes = row.passes.map(p => ({ ...p }));
  const metrics = scoreDecode({ ...row, passes });
  assert.deepEqual(passes.map(p => p.accepted), row.passes.map(p => p.accepted), 'per-pass accept count mismatch');
  for (const [key, value] of Object.entries(metrics)) assert.equal(row[key], value, `inconsistent ${key}`);
  if (mode === 'decode-profile') {
    for (const key of profileKeys) if (row.counters?.[key] !== null) nonnegative(row.counters?.[key], key);
    assert.equal(row.arrivalIntervalsMs?.length, row.outputTokens - 1, 'incomplete arrival intervals');
    for (const ms of row.arrivalIntervalsMs) nonnegative(ms, 'arrival interval');
    const { timestampQuery, status, gpuTimeDecodeMs, steps } = row.profile;
    assert.equal(typeof timestampQuery, 'boolean');
    assert(Array.isArray(steps));
    assert.equal(status, steps.length ? 'observed' : 'unavailable');
    if (steps.length) { assert.equal(timestampQuery, true); positive(gpuTimeDecodeMs, 'GPU duration'); }
    else assert.equal(gpuTimeDecodeMs, null);
    let end = -1;
    for (const step of steps) {
      count(step.step, 'profile step');
      assert(step.step >= end && count(step.count, 'profile step count') > 0);
      end = step.step + step.count;
      assert(count(step.measuredPasses, 'timestamped passes') > 0 && Object.keys(step.byLabelMs).length > 0);
      for (const ms of Object.values(step.byLabelMs)) nonnegative(ms, 'GPU label duration');
    }
  }
}

function checkPrefill(row, setup) {
  assert.equal(row.rollback, 'delta');
  assert.equal(row.prefillChunk, setup.prefillChunk);
  assert.equal(row.outputTokens, 0);
  count(row.greedyToken, 'prefill greedy token');
  assert.match(row.logitsSha256, hashPattern);
  for (const key of ['wallMs', 'prefillMs', 'throughputTokensPerSecond']) positive(row[key], key);
  assert(Math.abs(row.throughputTokensPerSecond - 1000000 / row.prefillMs) < 1e-6, 'prefill rate mismatch');
  checkSpans(row.spans, row.promptTokens, row.prefillChunk);
}

function parseProcess(path, rows) {
  const setup = validateSetup(rows);
  const done = one(rows, 'experiment-complete');
  assert.equal(done.mode, setup.mode);
  assert.equal(done.runIndex, setup.runIndex);
  assert.equal(done.pass, true);
  assert(!rows.some(r => r.type === 'experiment-error'), 'experiment failed');
  const correct = setup.mode === 'verify-correctness';
  const phases = correct ? ['control', 'correctness'] : ['warmup', 'measured'];
  const prefill = setup.mode === 'prefill-only';
  const byKey = new Map();
  const expectedWorkloads = prefill ? ['1000'] : ['short', '1000'];
  const expectedWidths = prefill ? [setup.prefillChunk] : setup.mode === 'decode-profile' ? [0] : widths;
  for (const row of rows.filter(r => r.type === (prefill ? 'prefill-request' : 'decode-request'))) {
    const width = prefill ? row.prefillChunk : row.width;
    assert.equal(row.runIndex, setup.runIndex);
    assert(expectedWorkloads.includes(row.workload) && expectedWidths.includes(width), 'unexpected workload or width');
    assert(phases.includes(row.phase), 'unexpected phase');
    if (row.phase === 'control') assert.equal(width, 0, 'unexpected control candidate');
    if (!prefill) {
      const order = setup.mode === 'decode-profile' || row.phase === 'control' ? [0] : [[0, 1, 2, 4], [2, 4, 0, 1], [4, 2, 1, 0]][setup.runIndex];
      assert.equal(row.position, order.indexOf(width), 'wrong arm position');
    }
    assert.deepEqual([row.promptTokens, row.inputSha256], inputs[row.workload], 'frozen input differs');
    assert.equal(typeof row.overlap, 'boolean', 'missing overlap result');
    count(row.watchGpuNs, 'watchGpuNs');
    assert.equal(row.overlap, row.watchGpuNs > 0, 'inconsistent external GPU activity');
    if (prefill) checkPrefill(row, setup); else checkDecode(row, setup.mode);
    const key = [row.workload, width, row.phase].join('/');
    assert(!byKey.has(key), `duplicate ${key}`);
    byKey.set(key, row);
  }
  for (const workload of expectedWorkloads) for (const width of expectedWidths) {
    for (const phase of phases.filter(phase => phase !== 'control' || width === 0)) assert(byKey.has([workload, width, phase].join('/')), `incomplete ${workload}/${width}/${phase}`);
  }
  if (correct) {
    const forced = rows.filter(r => r.type === 'forced-rejection');
    assert.equal(forced.length, 2, 'missing forced rejection');
    for (const [index, r] of forced.entries()) {
      assert.equal(r.runIndex, setup.runIndex);
      assert.equal(r.rollback, ['full', 'delta'][index]);
      assert(r.pass === true && r.cursor === 1022 && r.window === 1024 && r.accepted === 2);
      assert(r.proposed.length === 4 && r.ordinary.length === 7 && r.tokens.length === 3 && r.continuation.length === 4);
      assert.deepEqual(r.proposed.slice(0, 2), r.ordinary.slice(0, 2));
      assert.notEqual(r.proposed[2], r.ordinary[2]);
      assert.deepEqual([...r.tokens, ...r.continuation], r.ordinary);
      assert.equal(r.passes.length, 1);
      const [pass] = r.passes;
      checkReadout(pass); checkReadout(pass.replay);
      assert.equal(pass.startPos, r.cursor);
      assert.equal(pass.targetRows, 5);
      assert.equal(pass.readoutBytes, 5 * logitRowBytes);
      assert.deepEqual(pass.inputIds.slice(1), r.proposed);
      assert.equal(pass.replay.startPos, r.cursor);
      assert.equal(pass.replay.readoutBytes, logitRowBytes, 'incomplete forced replay logits');
      assert.deepEqual(pass.replay.inputIds, pass.inputIds.slice(0, 3));
      assert.equal(r.snapshot.currentSeqLen, 1025);
      assert.equal(r.snapshot.kvSeqLen, 1025);
      assert(r.snapshot.slotSeqLens.length > 0 && r.snapshot.slotSeqLens.every(n => n === 1025));
      positive(r.snapshot.bytes, 'committed state bytes'); assert.match(r.snapshot.sha256, hashPattern);
      assert.deepEqual(r.snapshot, forced[0].snapshot);
      assert.deepEqual(r.ordinary, forced[0].ordinary);
      count(r.watchGpuNs, 'forced-rejection watchGpuNs'); assert.equal(r.overlap, r.watchGpuNs > 0);
    }
    for (const workload of expectedWorkloads) for (const width of expectedWidths) {
      assert.deepEqual(byKey.get([workload, width, 'correctness'].join('/')).tokenIds,
        byKey.get([workload, 0, 'control'].join('/')).tokenIds, 'full-checkpoint output mismatch');
    }
  }
  const costs = new Map();
  if (setup.mode === 'verify-timing') {
    for (const row of rows.filter(r => r.type === 'controlled-verify-cost')) {
      const { workload, width, outcome } = row;
      assert(workload in inputs && widths.slice(1).includes(width));
      assert.equal(row.runIndex, setup.runIndex);
      assert.deepEqual([row.promptTokens, row.inputSha256], inputs[workload]);
      assert.equal(row.cursor, row.promptTokens);
      assert.equal(row.rollback, 'delta');
      count(row.watchGpuNs, 'controlled watchGpuNs'); assert.equal(row.overlap, row.watchGpuNs > 0);
      positive(row.verifyWallMs, 'controlled verifyWallMs');
      assert(['first-rejected', 'all-accepted'].includes(outcome));
      const reject = outcome === 'first-rejected';
      assert.equal(row.accepted, reject ? 0 : width);
      const ordinary = byKey.get([workload, 0, 'measured'].join('/')).tokenIds;
      assert.deepEqual(row.tokens, ordinary.slice(1, row.accepted + 2));
      const proposal = ordinary.slice(1, width + 1);
      if (reject) proposal[0] = (proposal[0] + 1) % logicalVocabSize;
      assert.deepEqual(row.proposal, proposal);
      assert.equal(row.passes.length, 1);
      const [pass] = row.passes;
      checkReadout(pass);
      assert.equal(pass.startPos, row.cursor);
      assert.equal(pass.targetRows, width + 1);
      assert.equal(pass.readoutBytes, (width + 1) * logitRowBytes);
      assert.deepEqual(pass.inputIds, [ordinary[0], ...proposal]);
      assert.equal(pass.replay?.inputIds.length ?? 0, reject ? 1 : 0);
      if (reject) {
        checkReadout(pass.replay);
        assert.equal(pass.replay.startPos, row.cursor);
        assert.equal(pass.replay.readoutBytes, logitRowBytes);
        assert.deepEqual(pass.replay.inputIds, [ordinary[0]]);
      }
      const key = [workload, width, outcome].join('/');
      assert(!costs.has(key), `duplicate controlled pass ${key}`);
      costs.set(key, row);
    }
    assert.equal(costs.size, 12, 'missing prescribed controlled verification passes');
  }
  const settled = rows.at(-1).memory;
  const peakBytes = count(settled?.devicePeakBytes, 'peak device buffer bytes');
  const settledBytes = count(settled?.deviceLiveBytes, 'settled device buffer bytes');
  assert(peakBytes > 0 && settledBytes <= peakBytes && peakBytes <= setup.deviceBudgetBytes,
    'teardown memory counters outside process allocation budget');
  return { path, setup, byKey, costs, memory: { peakBytes, settledBytes } };
}

const configurationOf = process => ({
  commit: process.setup.commit, adapter: process.setup.adapter, node: process.setup.node,
  guards: process.setup.guards, deviceBudgetBytes: process.setup.deviceBudgetBytes,
});

function outputKey(row) {
  return row.type === 'prefill-request' ? [row.greedyToken, row.logitsSha256] : [row.tokensSha256];
}

function arm(process, workload, width) {
  return ['warmup', 'measured'].map(phase => process.byKey.get([workload, width, phase].join('/')));
}

function compare(pairs, kind) {
  const exclusions = [], quiet = [];
  const signatures = new Map();
  for (const { runIndex, left, right } of pairs) {
    if (!left || !right) { exclusions.push({ runIndex, reason: 'missing paired process' }); continue; }
    const rows = [...left, ...right];
    let parity = true;
    for (const row of rows) {
      const value = JSON.stringify([row.inputSha256, row.promptTokens, ...outputKey(row)]);
      if (!signatures.has(row.workload)) signatures.set(row.workload, value);
      if (signatures.get(row.workload) !== value) parity = false;
    }
    if (!parity) exclusions.push({ runIndex, reason: 'input or output parity failed' });
    else if (left[1].overlap || right[1].overlap) exclusions.push({ runIndex, reason: 'GPU overlap' });
    else quiet.push({ runIndex, left: left[1], right: right[1] });
  }
  const parityFailed = exclusions.some(e => e.reason.includes('parity'));
  const describe = selector => median(quiet.map(selector));
  const wall = kind === 'prefill' ? 'wallMs' : 'totalMs';
  const savings = quiet.map(pair => 1 - pair.right[wall] / pair.left[wall]);
  const saving = median(savings);
  let verdict = 'inconclusive';
  if (parityFailed) verdict = 'parity-fail';
  else if (quiet.length >= 3 && kind === 'profile') verdict = 'profiled';
  else if (quiet.length >= 3) {
    const baseline = quiet.map(p => p.left[wall]);
    const spread = (Math.max(...baseline) - Math.min(...baseline)) / median(baseline);
    const floor = Math.max(0.01, spread);
    if (savings.every(v => v > 0) && saving > floor) verdict = 'win';
    if (savings.every(v => v < 0) && -saving > floor) verdict = 'regression';
  }
  const decision = { verdict, pairedProcesses: quiet.map(p => p.runIndex), excluded: exclusions };
  if (!quiet.length) return { ...decision, verdict: parityFailed ? 'parity-fail' : 'unavailable',
    reason: pairs.length ? 'no complete quiet pairs' : 'no completed process' };
  if (kind === 'profile') {
    const perStep = key => Object.fromEntries(['left', 'right'].map((side, i) => {
      const samples = quiet.filter(p => p[side].counters[key] !== null);
      return [i ? 'long' : 'short', { n: samples.length,
        median: median(samples.map(p => p[side].counters[key] / (p[side].outputTokens - 1))) }];
    }));
    const contexts = {};
    for (const [side, label] of [['left', 'short'], ['right', '1000']]) {
      const profiled = quiet.map(pair => pair[side]);
      const samples = profiled.filter(row => row.profile.status === 'observed');
      const labels = new Set(samples.flatMap(row => row.profile.steps.flatMap(s => Object.keys(s.byLabelMs))));
      const gpuMsPerTimestampedStep = {};
      for (const name of labels) {
        const values = samples.map(row => {
          const seen = row.profile.steps.filter(s => Object.hasOwn(s.byLabelMs, name));
          return seen.length ? seen.reduce((sum, s) => sum + s.byLabelMs[name], 0) / seen.reduce((sum, s) => sum + s.count, 0) : null;
        }).filter(v => v !== null);
        gpuMsPerTimestampedStep[name] = { n: values.length, median: median(values) };
      }
      contexts[label] = { timestampedProcesses: samples.map(row => row.runIndex),
        timestampStatus: samples.length >= 3 ? 'observed' : samples.length ? 'inconclusive' : 'unavailable',
        arrivalIntervalP50Ms: median(profiled.map(row => median(row.arrivalIntervalsMs))),
        decodeWallMsPerOutputToken: median(profiled.map(row => row.decodeWallMs / (row.outputTokens - 1))),
        gpuMsPerTimestampedStep };
    }
    return { ...decision, contexts, perOrdinaryDecodeStep: Object.fromEntries(profileKeys.map(k => [k, perStep(k)])) };
  }
  const wallSummary = { baseline: describe(p => p.left[wall]), candidate: describe(p => p.right[wall]) };
  if (kind === 'prefill') return { ...decision, wallMs: wallSummary, medianPairedSaving: saving,
    tokensPerSecond: { baseline: describe(p => p.left.throughputTokensPerSecond), candidate: describe(p => p.right.throughputTokensPerSecond) } };
  const totalAccepted = quiet.reduce((n, p) => n + p.right.accepted, 0);
  return { ...decision, completedRequestMs: wallSummary, medianPairedSaving: saving,
    completedRequestMsPerEmittedToken: {
      ordinary: describe(p => p.left.totalMs / p.left.outputTokens),
      lookup: describe(p => p.right.totalMs / p.right.outputTokens),
    },
    ordinaryDecodeWallMsPerOutputToken: describe(p => p.left.decodeWallMs / (p.left.outputTokens - 1)),
    lookupDecodeWallMsPerOutputToken: describe(p => p.right.decodeWallMs / (p.right.outputTokens - 1)),
    pooledLookupDecodeWallMsPerAcceptedDraft: totalAccepted ? quiet.reduce((sum, p) => sum + p.right.decodeWallMs, 0) / totalAccepted : null,
    zeroAcceptedProcesses: quiet.filter(p => p.right.accepted === 0).map(p => p.runIndex),
    totalAccepted, totalProposed: quiet.reduce((sum, p) => sum + p.right.attempts, 0),
    measuredPasses: quiet.reduce((sum, p) => sum + p.right.passes.length, 0),
    replayedPasses: quiet.reduce((sum, p) => sum + p.right.passes.filter(pass => pass.replay).length, 0) };
}

export function summarize(receipts) {
  const runs = new Map(), invalid = [], identityErrors = [], seenProcesses = new Set();
  let identity = null;
  for (const { path, rows, error } of receipts) {
    try {
      assert(!error, error);
      const process = parseProcess(path, rows), setup = process.setup;
      const configuration = configurationOf(process);
      if (identity === null) identity = configuration;
      try { assert.deepEqual(configuration, identity); }
      catch { identityErrors.push(`${path}: mismatched runtime configuration`); }
      const processId = count(setup.processId, 'processId');
      assert(processId > 0);
      if (seenProcesses.has(processId)) identityErrors.push(`${path}: repeated process ID ${processId}`);
      seenProcesses.add(processId);
      const key = [setup.mode, setup.runIndex, setup.prefillChunk].join('/');
      if (runs.has(key)) identityErrors.push(`${path}: duplicate process ${key}`);
      runs.set(key, process);
    } catch (failure) { invalid.push({ path, reason: failure.message }); }
  }
  const result = { manifestHash, identity, receipts: [...runs.values()].map(p => ({ path: p.path, mode: p.setup.mode, runIndex: p.setup.runIndex, chunk: p.setup.prefillChunk, memory: p.memory })), invalid, identityErrors, minimumQuietProcesses: 3, comparisons: {} };
  const indices = mode => [...new Set([...runs.values()].filter(p => p.setup.mode === mode).map(p => p.setup.runIndex))].sort((a, b) => a - b);
  const get = (mode, runIndex, chunk, workload, width) => {
    const process = runs.get([mode, runIndex, chunk].join('/'));
    return process ? arm(process, workload, width) : null;
  };
  if (identityErrors.length) return { ...result, status: 'blocked', reason: 'receipts do not describe independent, equivalent processes' };
  const proofs = [...runs.values()].filter(p => p.setup.mode === 'verify-correctness');
  result.fixedLoopCorrectness = { status: proofs.length ? 'passed' : 'unavailable', paths: proofs.map(p => p.path) };
  for (const workload of ['short', '1000']) {
    for (const width of widths.slice(1)) {
      const mode = 'verify-timing';
      result.comparisons[`${mode}/${workload}/${width}`] = compare(indices(mode).map(runIndex => ({
        runIndex, left: get(mode, runIndex, 64, workload, 0), right: get(mode, runIndex, 64, workload, width),
      })), 'verify');
      const comparison = result.comparisons[`${mode}/${workload}/${width}`];
      if (comparison.measuredPasses === 0 && comparison.verdict === 'win') {
        comparison.verdict = 'inconclusive';
        comparison.reason = 'no natural proposal reached target verification';
      }
      if (!proofs.length && ['win', 'regression'].includes(comparison.verdict)) {
        comparison.verdict = 'inconclusive';
        comparison.reason = 'missing full-checkpoint verification';
      }
    }
  }
  for (const width of [128, 256]) {
    const mode = 'prefill-only';
    result.comparisons[`${mode}/1000/${width}`] = compare(indices(mode).map(runIndex => ({
      runIndex, left: get(mode, runIndex, 64, '1000', 64), right: get(mode, runIndex, width, '1000', width),
    })), 'prefill');
  }
  result.controlledCosts = {};
  for (const workload of Object.keys(inputs)) for (const width of widths.slice(1)) {
    for (const outcome of ['all-accepted', 'first-rejected']) {
      const key = [workload, width, outcome].join('/');
      const sources = [...runs.values()].filter(p => p.costs.has(key));
      const rows = sources.map(p => p.costs.get(key)).filter(r => !r.overlap);
      const med = fn => median(rows.map(fn));
      const reads = pass => pass.reads.reduce((n, r) => n + r.wallMs, 0);
      result.controlledCosts[key] = { status: rows.length >= 3 ? 'measured' : rows.length ? 'inconclusive' : 'unavailable',
        quietProcesses: rows.map(r => r.runIndex), overlappedProcesses: sources.filter(p => p.costs.get(key).overlap).map(p => p.setup.runIndex),
        verifyWallMs: med(r => r.verifyWallMs), targetWallMs: med(r => r.passes[0].wallMs),
        replayWallMs: med(r => r.passes[0].replay?.wallMs ?? 0), targetLogitBytes: med(r => r.passes[0].readoutBytes),
        targetObservedReadBytes: med(r => r.passes[0].reads.reduce((n, read) => n + read.bytes, 0)),
        targetObservedReadWallMs: med(r => reads(r.passes[0])),
        verifyWallMsPerAcceptedDraft: outcome === 'first-rejected' ? null : med(r => r.verifyWallMs / width) };
    }
  }
  const mode = 'decode-profile';
  result.comparisons[mode] = compare(indices(mode).map(runIndex => ({
    runIndex, left: get(mode, runIndex, 64, 'short', 0), right: get(mode, runIndex, 64, '1000', 0),
  })), 'profile');
  return result;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const paths = process.argv.slice(2);
  if (!paths.length) throw new Error('Usage: node tools/summarize-inkling-verification.js <receipt.jsonl>...');
  const result = summarize(paths.map(path => {
    try { return { path, rows: readReceipt(path) }; }
    catch (error) { return { path, error: error.message }; }
  }));
  console.log(JSON.stringify(result, null, 2));
  if (result.invalid.length || result.identityErrors.length
    || Object.values(result.comparisons).some(c => c.verdict === 'parity-fail')) process.exitCode = 1;
}
