import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { closeSync, openSync, readFileSync, writeSync } from 'node:fs';
import { endianness } from 'node:os';
import { basename } from 'node:path';

const BOAT900_SHA = '3922c6771defb373c1ff5602aee59ca1a7243c085b25be8919dd546341886427';
const NUMBERS1000_SHA = 'dbc0e2825d3db47ab53628335a7e005693f24236530aa91bf3be3666af8eb4ad';
const CONTINUATION = 96;
const MAX_ABS = 0.1; // Official checkpoint, F16 KV. See inkling-2-mini-onboarding.md, Phase 2B.
const digest = data => createHash('sha256').update(data).digest('hex');

export function confirmBoatPrompts(ctx) {
  const [short, long] = ctx.boats;
  assert.equal(short.length, 900);
  assert.equal(long.length, 1000);
  assert.deepEqual(long.slice(0, 900), short);
  assert.equal(ctx.hashJson(short), BOAT900_SHA, 'Repeated boat prompt differs from the archived audit');
}

// Reconstruct the nearest previous occurrence of the longest legal suffix at an observed
// target call. Compare its continuation to what the target actually scored.
export function locateLookupSource(history, proposal) {
  for (let n = Math.min(4, history.length - 1); n >= 3; n--) {
    const suffix = history.length - n;
    for (let source = suffix - 1; source >= 0; source--) {
      if (!history.slice(source, source + n).every((id, i) => id === history[suffix + i])) continue;
      assert.deepEqual(history.slice(source + n, source + n + proposal.length), proposal, 'Lookup provenance differs from scored input');
      return { sourceStart: source, suffixStart: suffix, matchTokens: n, distance: suffix - source };
    }
  }
  throw new Error('Real target call has no matching lookup source');
}

function floatBytes(row) {
  assert(row instanceof Float32Array);
  return Buffer.from(row.buffer, row.byteOffset, row.byteLength);
}

export function compareChunkRow(actual, expected) {
  assert(actual instanceof Float32Array && expected instanceof Float32Array && actual.length > 0);
  assert.equal(actual.length, expected.length);
  const aBits = new Uint32Array(actual.buffer, actual.byteOffset, actual.length);
  const bBits = new Uint32Array(expected.buffer, expected.byteOffset, expected.length);
  let maxAbs = 0, maxIndex = 0, squaredError = 0, identicalBits = 0, outside = 0;
  for (let i = 0; i < actual.length; i++) {
    const diff = Math.abs(actual[i] - expected[i]);
    assert(Number.isFinite(diff), 'Nonfinite output logit');
    if (diff > maxAbs) { maxAbs = diff; maxIndex = i; }
    if (diff > MAX_ABS) outside++;
    if (aBits[i] === bBits[i]) identicalBits++;
    squaredError += diff * diff;
  }
  return { maxAbs, maxIndex, rmse: Math.sqrt(squaredError / actual.length), identicalBits, outside, entries: actual.length };
}

function writeRows(path, rows) {
  assert.equal(endianness(), 'LE', 'Receipt format requires little-endian float32');
  const fd = openSync(path, 'wx', 0o600);
  const hash = createHash('sha256');
  let bytes = 0;
  try {
    for (const row of rows) {
      const data = floatBytes(row);
      hash.update(data);
      for (let offset = 0; offset < data.length;) {
        const n = writeSync(fd, data, offset, data.length - offset);
        assert(n > 0, 'Logit output stalled');
        offset += n;
      }
      bytes += data.length;
    }
  } finally { closeSync(fd); }
  return { file: basename(path), format: 'row-major-f32le', rows: rows.length, vocab: rows[0].length, bytes, sha256: hash.digest('hex') };
}

function readOracle(ctx, ids, checkSpans) {
  assert.equal(endianness(), 'LE');
  const receipt = readFileSync(ctx.reference);
  const rows = receipt.toString('utf8').trim().split('\n').map(line => JSON.parse(line));
  const setup = rows.filter(r => r.type === 'setup');
  assert.equal(setup.length, 1);
  assert.equal(setup[0].mode, 'chunk-oracle');
  assert.equal(setup[0].prefillChunk, 1);
  assert.equal(setup[0].dirty, false);
  assert.equal(setup[0].commit, ctx.commit);
  assert.equal(setup[0].manifestHash, ctx.manifestHash);
  assert.equal(setup[0].deviceBudgetBytes, 24 * 1024 ** 3);
  assert.deepEqual(setup[0].guards, { gttGiB: 12, ramGiB: 32 });
  assert(rows.at(-1)?.type === 'teardown' && rows.at(-2)?.type === 'experiment-complete' && rows.at(-2).pass === true);
  const traces = rows.filter(r => r.type === 'chunk-trace');
  assert.equal(traces.length, 1);
  const [trace] = traces;
  assert.equal(trace.corpus, ctx.corpus);
  assert.equal(trace.kind, 'natural');
  assert.equal(trace.chunk, 1);
  assert.equal(trace.overlap, false, 'Oracle overlapped the watched provider');
  assert.deepEqual(trace.inputIds, ids);
  assert.equal(trace.inputSha256, ctx.hashJson(ids));
  checkSpans(trace.spans, ids.length, 1);
  assert.deepEqual(trace.tokenIds, trace.predicted);
  assert.equal(trace.tokensSha256, ctx.hashJson(trace.tokenIds));
  assert.deepEqual(trace.suppressTokenIds, ctx.greedy.suppressTokenIds);
  assert.equal(trace.tokenIds.length, CONTINUATION);
  assert.equal(trace.logits.format, 'row-major-f32le');
  assert.equal(trace.logits.rows, CONTINUATION);
  assert.equal(trace.logits.vocab, ctx.pipeline.modelConfig.vocabSize);
  const data = readFileSync(ctx.reference + '.natural.f32');
  assert.equal(trace.logits.sha256, digest(data));
  assert.equal(data.length, CONTINUATION * trace.logits.vocab * 4);
  const values = new Float32Array(data.buffer, data.byteOffset, data.length / 4);
  return { tokenIds: trace.tokenIds, receiptSha256: digest(receipt), rawSha256: trace.logits.sha256,
    rows: Array.from({ length: CONTINUATION }, (_, i) => values.subarray(i * trace.logits.vocab, (i + 1) * trace.logits.vocab)) };
}

async function generateRows(ctx, helpers, ids, forced = null) {
  const { pipeline, guarded, prefillChunk } = ctx, kind = forced ? 'oracle-history' : 'natural';
  const generator = pipeline.generator;
  ctx.setMode('delta');
  pipeline.reset();
  ctx.checkHost();
  let inPrefill = true, first = null;
  const rows = [], predicted = [], spans = [];
  // If free-running histories diverge, capture logits along the oracle history in a separate
  // diagnostic request. Sampling still uses the real greedy operation before token substitution.
  const sample = generator._sampleNextTokenFromLogits;
  let forcedIndex = 0;
  const restore = forced ? helpers.replaceMethod(generator, '_sampleNextTokenFromLogits', function (...args) {
    sample.apply(this, args);
    assert(forcedIndex < forced.length);
    return forced[forcedIndex++];
  }) : null;
  let output, totalMs, watch;
  const before = ctx.watch(), start = performance.now();
  try {
    output = await pipeline.generateTokenIds('', { ...ctx.greedy, inputIds: ids, maxTokens: CONTINUATION,
      repetitionPenalty: 1, speculation: null, profile: false,
      _onAfterLoopSlotKVWrite: guarded((step, span) => {
        if (inPrefill && step.stateSlotId === 0) {
          if (span.numTokens === 1) ctx.checkHost();
          spans.push([span.startPos, span.numTokens]);
        }
      }),
      onLogits: (row, info) => { rows.push(row); predicted.push(info.tokenId); },
      onToken: () => { if (first === null) first = performance.now(); inPrefill = false; },
    });
    totalMs = performance.now() - start;
    watch = helpers.watchResult(ctx, before);
  } finally { restore?.(); }
  assert.equal(rows.length, CONTINUATION);
  assert.equal(output.tokenIds.length, CONTINUATION);
  assert.deepEqual(output.inputTokenIds, ids);
  assert.equal(output.stats.loopRollbackMode, 'delta');
  assert.equal(output.stats.speculationAttempts, 0);
  assert.deepEqual(output.tokenIds, forced ?? predicted);
  if (forced) assert.equal(forcedIndex, CONTINUATION);
  helpers.checkSpans(spans, ids.length, prefillChunk);
  assert(rows.every(row => row instanceof Float32Array && row.length === pipeline.modelConfig.vocabSize && row.every(Number.isFinite)));
  const logits = writeRows(ctx.receiptPath + '.' + kind + '.f32', rows);
  const ttftMs = first - start, decodeWallMs = totalMs - ttftMs;
  assert([ttftMs, decodeWallMs, totalMs].every(n => Number.isFinite(n) && n > 0));
  ctx.record({ type: 'chunk-trace', corpus: ctx.corpus, kind, chunk: prefillChunk, spans, inputIds: ids, inputSha256: ctx.hashJson(ids),
    tokenIds: output.tokenIds, predicted, tokensSha256: ctx.hashJson(output.tokenIds), suppressTokenIds: ctx.greedy.suppressTokenIds,
    repetitionPenalty: 1, temperature: 0, seed: 0, logits, totalMs, ttftMs, decodeWallMs,
    requestWallMsPerOutputToken: totalMs / CONTINUATION, decodeWallMsPerOutputToken: decodeWallMs / (CONTINUATION - 1),
    prefillMs: output.stats.prefillTimeMs, ...watch, memory: ctx.memory() });
  return { rows, tokenIds: output.tokenIds, predicted, overlap: watch.overlap };
}

export async function runChunkComparison(ctx, helpers) {
  confirmBoatPrompts(ctx);
  assert.equal(ctx.hashJson(ctx.longIds), NUMBERS1000_SHA, 'Counting prompt differs from the archived audit');
  const ids = { boat900: ctx.boats[0], boat1000: ctx.boats[1], numbers1000: ctx.longIds }[ctx.corpus];
  const oracle = ctx.mode === 'chunk-parity' ? readOracle(ctx, ids, helpers.checkSpans) : null;
  const natural = await generateRows(ctx, helpers, ids);
  if (!oracle) {
    assert(!natural.overlap, 'Oracle overlapped the watched provider');
    return;
  }
  const firstMismatch = natural.tokenIds.findIndex((id, i) => id !== oracle.tokenIds[i]);
  const matchingHistory = firstMismatch === -1 ? natural : await generateRows(ctx, helpers, ids, oracle.tokenIds);
  const steps = matchingHistory.rows.map((row, i) => ({ index: i, position: ids.length - 1 + i,
    greedyToken: matchingHistory.predicted[i], oracleToken: oracle.tokenIds[i], ...compareChunkRow(row, oracle.rows[i]) }));
  const logitsPass = steps.every(step => step.outside === 0), tokensPass = firstMismatch === -1;
  const quiet = !natural.overlap && !matchingHistory.overlap;
  const pass = quiet && logitsPass && tokensPass;
  ctx.record({ type: 'chunk-verdict', corpus: ctx.corpus, chunk: ctx.prefillChunk, tokensPass, logitsPass, quiet, pass,
    firstDifferentOutput: tokensPass ? null : firstMismatch, matchedHistory: tokensPass ? 'natural' : 'oracle-history',
    comparison: { oracleReceiptSha256: oracle.receiptSha256, oracleLogitsSha256: oracle.rawSha256,
      maxAbsInclusive: MAX_ABS, requiredGreedyMatches: CONTINUATION, scope: 'output-logits-and-tokens' }, steps });
  assert(pass, 'Chunk qualification failed; see chunk-verdict and retained f32 traces');
}

export async function runBoatLookup(ctx, decode) {
  confirmBoatPrompts(ctx);
  const { runIndex, hashJson } = ctx, window = ctx.pipeline.modelConfig.slidingWindow;
  assert.equal(window, 1024);
  const workloads = [['boat900', ctx.boats[0]], ['boat1000', ctx.boats[1]]];
  if (runIndex === 1) workloads.reverse();
  const widths = [[0, 1, 2, 4], [2, 4, 0, 1], [4, 2, 1, 0]][runIndex];
  let allParity = true;
  for (const [workload, ids] of workloads) {
    ctx.record({ type: 'lookup-prompt', workload, inputIds: ids, inputSha256: hashJson(ids), runIndex,
      lookup: { minMatchTokens: 3, maxMatchTokens: 4, maxRejectedBlocks: 1 }, outputTokens: CONTINUATION,
      window, suppressTokenIds: ctx.greedy.suppressTokenIds, lastDecodeInputPosition: ids.length + CONTINUATION - 2 });
    let previousOrdinary;
    for (const phase of ['warmup', 'measured']) {
      const rows = new Map();
      for (const [position, width] of widths.entries()) {
        rows.set(width, await decode(ctx, workload, ids, width, 'delta', phase, position, CONTINUATION));
      }
      const ordinary = rows.get(0);
      if (previousOrdinary) assert.deepEqual(ordinary.tokenIds, previousOrdinary);
      previousOrdinary = ordinary.tokenIds;
      for (const width of [1, 2, 4]) {
        const arm = rows.get(width);
        const mismatch = ordinary.tokenIds.findIndex((id, i) => id !== arm.tokenIds[i]);
        const tokensPass = mismatch === -1;
        const quiet = !ordinary.overlap && !arm.overlap;
        const sourceDistances = arm.passes.map(pass => pass.lookupSource.distance);
        const auditFirst16Sha256 = workload === 'boat900' ? 'ee8dae24c343ce4530172d62551c976b2a82fdb131f378ec259cc02e8390080c' : null;
        ctx.record({ type: 'lookup-pair', runIndex, workload, phase, width, tokensPass, quiet, firstMismatch: tokensPass ? null : mismatch,
          promptTokens: ids.length, outputTokens: CONTINUATION, eligibleForTiming: tokensPass && quiet,
          ordinaryRequestMsPerOutput: ordinary.requestWallMsPerOutputToken, lookupRequestMsPerOutput: arm.requestWallMsPerOutputToken,
          ordinaryDecodeMsPerOutput: ordinary.decodeWallMsPerOutputToken, lookupDecodeMsPerOutput: arm.decodeWallMsPerOutputToken,
          fullRequestRatio: arm.totalMs / ordinary.totalMs, attempts: arm.attempts, accepted: arm.accepted,
          decodeMsPerAcceptedDraft: arm.decodeMsPerAcceptedDraft, sourceDistances,
          decodeInputsStrictlyBeyondWindow: Math.max(0, ids.length + CONTINUATION - 2 - window),
          targetsStrictlyBeyondWindow: arm.passes.filter(pass => pass.startPos > window).length,
          targetsAtOrBeyondWindow: arm.passes.filter(pass => pass.startPos >= window).length,
          lookupSourcesFartherThanWindow: sourceDistances.filter(distance => distance > window).length,
          archivedFirst16Match: auditFirst16Sha256 ? hashJson(ordinary.tokenIds.slice(0, 16)) === auditFirst16Sha256 : null });
        allParity &&= tokensPass;
      }
    }
  }
  assert(allParity, 'One or more boat lookup requests differ from their matched ordinary control');
}
