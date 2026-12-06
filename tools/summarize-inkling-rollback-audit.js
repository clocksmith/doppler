#!/usr/bin/env node
// Pairs the per-process receipts of `bench-inkling-rollback.js audit` (one full and one delta
// process per run index) and reports, per workload and phase, the paired saving of delta over
// full in completed-request time, TTFT and median decode interval, plus load time and memory.
//
// Every pair must produce the same output tokens; a mismatch fails that workload. Pairs during
// which the watched public process used the GPU are excluded. A workload is a `win` only when
// there are at least MIN_PAIRS quiet pairs, delta is faster in every one, the median saving is at
// least MIN_WORTH, and the saving exceeds full mode's own spread across repeats; `regression` when the median saving is below
// -max(MIN_WORTH, spread); otherwise `inconclusive`.
//
//   node tools/summarize-inkling-rollback-audit.js <receipt.jsonl>... [--out summary.json]
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';

const MIN_WORTH = 0.01;
const MIN_PAIRS = 3;
const IDENTITY_KEYS = ['commit', 'manifestHash', 'prefillChunk', 'deviceBudgetBytes', 'node'];

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function readReceipt(path) {
  const rows = readFileSync(path, 'utf8').trim().split('\n').map((line) => JSON.parse(line));
  const setup = rows.find((row) => row.type === 'setup');
  assert(setup?.mode === 'audit', `${path}: not an audit receipt`);
  return {
    path,
    setup,
    load: rows.find((row) => row.type === 'load') ?? null,
    requests: rows.filter((row) => row.type === 'audit-request'),
    process: rows.find((row) => row.type === 'audit-process') ?? null,
    teardown: rows.find((row) => row.type === 'teardown') ?? null,
  };
}

function savings(pairs, key) {
  return pairs.map(({ full, delta }) => 1 - delta[key] / full[key]);
}

function describe(values) {
  return values.length === 0 ? null
    : { median: median(values), min: Math.min(...values), max: Math.max(...values), n: values.length };
}

function summarize(paths) {
  const receipts = paths.map(readReceipt);
  const identity = Object.fromEntries(IDENTITY_KEYS.map((key) => [key, receipts[0].setup[key]]));
  identity.adapter = receipts[0].setup.adapter;
  for (const receipt of receipts) {
    for (const key of IDENTITY_KEYS) {
      assert.deepEqual(receipt.setup[key], identity[key], `${receipt.path}: ${key} differs from the other receipts`);
    }
    assert.equal(receipt.setup.dirty, false, `${receipt.path}: recorded from a dirty tree`);
  }
  const complete = receipts.filter((receipt) => receipt.process !== null);
  const failedRuns = receipts.filter((receipt) => receipt.process === null).map((receipt) => receipt.path);
  const runs = new Map();
  for (const receipt of complete) {
    const { runIndex, rollback } = receipt.setup;
    const run = runs.get(runIndex) ?? {};
    assert(!run[rollback], `run ${runIndex} has two ${rollback} receipts`);
    run[rollback] = receipt;
    runs.set(runIndex, run);
  }
  const pairedRuns = [...runs.entries()].filter(([, run]) => run.full && run.delta).sort(([a], [b]) => a - b);

  const inputs = new Map();
  const groups = new Map();
  const fullSpread = new Map();
  const parityFailures = [];
  let excluded = 0;
  for (const [runIndex, run] of pairedRuns) {
    for (const full of run.full.requests) {
      const delta = run.delta.requests.find((row) => row.workload === full.workload && row.rep === full.rep);
      assert(delta, `run ${runIndex}: delta has no ${full.workload} rep ${full.rep}`);
      for (const row of [full, delta]) {
        const known = inputs.get(row.workload);
        assert(!known || known === row.inputSha256, `${row.workload}: prompt differs between processes`);
        inputs.set(row.workload, row.inputSha256);
      }
      if (full.tokensSha256 !== delta.tokensSha256) {
        parityFailures.push({ runIndex, workload: full.workload, rep: full.rep });
        continue;
      }
      if (full.overlap || delta.overlap) {
        excluded += 1;
        continue;
      }
      const phases = full.rep === 0 ? ['first', ...(full.phase === 'first-after-load' ? ['first-after-load'] : [])] : ['warm'];
      for (const phase of phases) {
        const key = `${full.workload}|${phase}`;
        groups.set(key, [...(groups.get(key) ?? []), { full, delta }]);
      }
    }
    for (const workload of new Set(run.full.requests.map((row) => row.workload))) {
      const warm = run.full.requests.filter((row) => row.workload === workload && row.rep > 0).map((row) => row.totalMs);
      if (warm.length > 1) {
        const spread = (Math.max(...warm) - Math.min(...warm)) / median(warm);
        fullSpread.set(workload, Math.max(fullSpread.get(workload) ?? 0, spread));
      }
    }
  }

  const workloads = {};
  for (const [key, pairs] of [...groups.entries()].sort()) {
    const [workload, phase] = key.split('|');
    const total = savings(pairs, 'totalMs');
    const spread = fullSpread.get(workload) ?? null;
    const failed = parityFailures.some((failure) => failure.workload === workload);
    const med = median(total);
    const wins = pairs.filter(({ full, delta }) => delta.totalMs < full.totalMs).length;
    let verdict = 'inconclusive';
    if (failed) verdict = 'parity-fail';
    else if (pairs.length >= MIN_PAIRS && wins === pairs.length && med >= MIN_WORTH && (spread === null || med > spread)) verdict = 'win';
    else if (med <= -Math.max(MIN_WORTH, spread ?? 0)) verdict = 'regression';
    (workloads[workload] ??= {})[phase] = {
      pairs: pairs.length,
      deltaWins: wins,
      completedRequestSaving: describe(total),
      ttftSaving: describe(savings(pairs, 'ttftMs')),
      decodeP50Saving: describe(savings(pairs, 'decodeIntervalP50Ms')),
      medianTotalMs: { full: median(pairs.map((p) => p.full.totalMs)), delta: median(pairs.map((p) => p.delta.totalMs)) },
      snapshotBytesPerRequest: { full: pairs[0].full.snapshotBytes, delta: pairs[0].delta.snapshotBytes },
      promptTokens: pairs[0].full.promptTokens,
      outputTokens: pairs[0].full.outputTokens,
      fullWarmSpread: spread,
      verdict,
    };
  }

  const loads = pairedRuns.filter(([, run]) => run.full.load && run.delta.load)
    .map(([, run]) => ({ full: run.full.load, delta: run.delta.load }));
  const memory = Object.fromEntries(['full', 'delta'].map((mode) => [mode, pairedRuns.map(([runIndex, run]) => ({
    runIndex,
    settledLiveBytes: run[mode].process.memory.deviceLiveBytes,
    peakBytes: run[mode].process.memory.devicePeakBytes,
    minGttFreeSeen: Math.min(...run[mode].requests.map((row) => row.memory.host?.gttFree ?? Infinity)),
  }))]));
  return {
    identity,
    receipts: receipts.map((receipt) => receipt.path),
    pairedRuns: pairedRuns.map(([runIndex, run]) => ({ runIndex, order: run.full.process.order,
      firstStarted: run.full.setup.at < run.delta.setup.at ? 'full' : 'delta' })),
    failedRuns,
    excludedPairs: excluded,
    parityFailures,
    minWorth: MIN_WORTH,
    minPairs: MIN_PAIRS,
    load: { pairs: loads.length, saving: describe(savings(loads, 'durationMs')),
      medianMs: loads.length ? { full: median(loads.map((l) => l.full.durationMs)), delta: median(loads.map((l) => l.delta.durationMs)) } : null },
    memory,
    workloads,
  };
}

function main() {
  const args = process.argv.slice(2);
  const outIndex = args.indexOf('--out');
  const out = outIndex === -1 ? null : args[outIndex + 1];
  const paths = outIndex === -1 ? args : args.filter((_, i) => i !== outIndex && i !== outIndex + 1);
  assert(paths.length >= 2 && (outIndex === -1 || out),
    'Usage: node tools/summarize-inkling-rollback-audit.js <receipt.jsonl>... [--out summary.json]');
  const summary = summarize(paths);
  const text = `${JSON.stringify(summary, null, 2)}\n`;
  if (out) writeFileSync(out, text);
  process.stdout.write(text);
}

main();
