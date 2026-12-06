import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { LOOP_CONV_BUFFER_KINDS } from '../src/inference/pipelines/text/loop/loop-session.js';
import { resolveGenerateOptions } from '../src/inference/pipelines/text/generator/session/generator-runtime.js';
import { verifySpeculativeTokens } from '../src/inference/pipelines/text/generator/session/speculative-runtime.js';

import { runHoldout } from './inkling-holdout.js';
import { runChunkComparison, runBoatLookup, locateLookupSource } from './inkling-chunk-comparison.js';
import { profileDecodeRequest } from './inkling-decode-profile.js';
import { runInklingAcceptance } from './inkling-acceptance-benchmark.js';

export const experimentModes = ['verify-correctness', 'verify-acceptance', 'verify-timing', 'prefill-only', 'decode-profile', 'kernel-profile', 'execution-receipt', 'holdout', 'boat-lookup', 'chunk-oracle', 'chunk-parity'];
const OUTPUT_TOKENS = 32;
const counterNames = ['decodeRecordMs', 'decodeRecordOps', 'decodeRecordPasses', 'decodeSubmitWaitMs',
  'decodeReadbackWaitMs', 'decodeReadbackMapWaitMs', 'decodeReadbackCopyMs'];

export function validateExperimentFlags(mode, flags) {
  for (const [name, value] of Object.entries({ 'device-budget-gib': 24, 'guard-gtt-gib': 12, 'guard-ram-gib': 32 })) {
    assert.equal(flags[name], value, `Physical experiment requires --${name} ${value}`);
  }
  assert(Number.isSafeInteger(flags['watch-gpu-pid']) && flags['watch-gpu-pid'] > 0, 'Physical experiment requires --watch-gpu-pid PID');
  assert([0, 1, 2].includes(flags['run-index']), 'Physical experiment requires --run-index 0, 1 or 2');
  const allowedChunks = mode === 'chunk-oracle' ? [1] : ['prefill-only', 'chunk-parity'].includes(mode) ? [64, 128, 256] : [64];
  assert(allowedChunks.includes(flags['prefill-chunk']), 'Unsupported --prefill-chunk for this mode');
  if (mode === 'chunk-oracle' || mode === 'chunk-parity') {
    assert(['boat900', 'boat1000', 'numbers1000'].includes(flags.corpus), 'Expected --corpus boat900|boat1000|numbers1000');
    assert.equal(Boolean(flags.reference), mode === 'chunk-parity', 'Only chunk-parity requires --reference ORACLE.jsonl');
  }
  assert(!flags.rollback, 'Experiment selects the matched rollback modes internally');
}

function positive(value, name) {
  assert(Number.isFinite(value) && value > 0, `Expected a finite positive ${name}, received ${value}`);
  return value;
}

function watchResult(ctx, before) {
  const watchGpuNs = Number(ctx.watch() - before);
  assert(Number.isSafeInteger(watchGpuNs) && watchGpuNs >= 0, 'Watched engine counter reset or became unreadable');
  return { watchGpuNs, overlap: watchGpuNs > 0 };
}

// Interpose only for the duration of one serial request, including cleanup on thrown verification.
function replaceMethod(object, name, replacement) {
  const descriptor = Object.getOwnPropertyDescriptor(object, name);
  object[name] = replacement;
  return () => {
    if (descriptor) Object.defineProperty(object, name, descriptor);
    else delete object[name];
  };
}

export async function traceTargetPasses(generator, pool, run) {
  const passes = [];
  let current = null;
  const prefill = generator._prefill;
  const read = pool.readBufferSlice;
  const restoreRead = replaceMethod(pool, 'readBufferSlice', async function (...args) {
    if (!current) return read.apply(this, args);
    const start = performance.now();
    const data = await read.apply(this, args);
    current.reads.push({ bytes: data.byteLength, wallMs: positive(performance.now() - start, 'read wallMs') });
    return data;
  });
  const restorePrefill = replaceMethod(generator, '_prefill', async function (ids, opts) {
    const startPos = this._state.currentSeqLen;
    const target = opts._returnAllLogits === true;
    const previous = passes.at(-1);
    if (!target && previous?.startPos !== startPos) return prefill.call(this, ids, opts);
    const entry = { startPos, inputIds: [...ids], reads: [] };
    if (target) {
      assert(ids.length >= 2, 'Verification must score a real proposal');
      entry.targetRows = ids.length;
      passes.push(entry);
    } else {
      assert(ids.length < previous.targetRows && !previous.replay, 'Unexpected verification replay');
      assert.deepEqual(ids, previous.inputIds.slice(0, ids.length));
      previous.replay = entry;
    }
    current = entry;
    const start = performance.now();
    try {
      const logits = await prefill.call(this, ids, opts);
      entry.wallMs = positive(performance.now() - start, 'target or replay wallMs');
      assert(logits instanceof Float32Array, 'Expected host-visible target logits');
      assert.equal(logits.length, (target ? ids.length : 1) * this._state.modelConfig.vocabSize);
      entry.readoutBytes = logits.byteLength;
      return logits;
    } finally { current = null; }
  });
  try { return { result: await run(), passes }; }
  finally { restorePrefill(); restoreRead(); }
}

export function scoreDecode({ passes, width, promptTokens, tokenIds, attempts, accepted, totalMs, ttftMs, decodeWallMs }) {
  [totalMs, ttftMs, decodeWallMs].forEach((n, i) => positive(n, ['totalMs', 'ttftMs', 'decodeWallMs'][i]));
  assert(tokenIds.length > 1 && Number.isSafeInteger(accepted) && accepted >= 0);
  let observedAttempts = 0, observedAccepted = 0;
  for (const pass of passes) {
    const draft = pass.inputIds.slice(1);
    const offset = pass.startPos - promptTokens + 1;
    assert(draft.length > 0 && draft.length <= width && offset >= 1);
    assert.equal(pass.inputIds[0], tokenIds[offset - 1], 'Target pass did not feed the live last token');
    assert(offset + draft.length <= tokenIds.length, 'Target pass exceeds the output');
    let matches = 0;
    while (matches < draft.length && draft[matches] === tokenIds[offset + matches]) matches++;
    assert.equal(pass.replay?.inputIds.length ?? 0, matches < draft.length ? matches + 1 : 0);
    pass.accepted = matches;
    observedAttempts += draft.length;
    observedAccepted += matches;
  }
  assert.equal(attempts, observedAttempts, 'Reported attempts differ from actual target rows');
  assert.equal(accepted, observedAccepted, 'Reported accepts differ from emitted tokens');
  return {
    decodeMsPerAcceptedDraft: accepted ? positive(decodeWallMs / accepted, 'ms per accepted draft') : null,
    usefulDecodeTokensPerSecond: positive((tokenIds.length - 1) * 1000 / decodeWallMs, 'decode throughput'),
    requestTokensPerSecond: positive(tokenIds.length * 1000 / totalMs, 'request throughput'),
  };
}

async function decode(ctx, workload, ids, width, rollback, phase, position, maxTokens = OUTPUT_TOKENS) {
  const { pipeline, pool, runIndex, hashJson } = ctx;
  ctx.setMode(rollback);
  pipeline.reset();
  ctx.checkHost();
  const before = ctx.watch();
  const arrivals = [];
  const profile = ctx.mode === 'decode-profile';
  const execute = () => traceTargetPasses(pipeline.generator, pool, async () => {
    arrivals.length = 0;
    const start = performance.now();
    const output = await pipeline.generateTokenIds('', { ...ctx.greedy, inputIds: ids, maxTokens, profile: false,
      repetitionPenalty: 1, speculation: width ? { mode: 'lookup', tokens: width, minMatchTokens: 3,
        maxMatchTokens: 4, maxRejectedBlocks: 1 } : null,
      onToken: () => arrivals.push(performance.now()) });
    const end = performance.now();
    return { ...output, totalMs: end - start, ttftMs: arrivals[0] - start, decodeWallMs: end - arrivals[0] };
  });
  const { result, passes, diagnostic } = profile ? await profileDecodeRequest({
    generator: pipeline.generator, timestampQueries: ctx.timestampQueries, queryCapacity: ctx.queryCapacity,
    reset: () => { ctx.checkHost(); pipeline.reset(); },
    recordRetry: cause => ctx.record({ type: 'profile-timestamp-retry', workload, phase, runIndex, cause }),
  }, execute) : await execute();
  const watch = watchResult(ctx, before);
  const { tokenIds, inputTokenIds, stats, totalMs, ttftMs, decodeWallMs } = result;
  if (profile) assert.equal(diagnostic.hostSteps.length, OUTPUT_TOKENS - 1, 'Missing ordinary decode phase measurements');
  assert.equal(arrivals.length, maxTokens);
  assert.equal(tokenIds.length, maxTokens);
  assert.deepEqual(inputTokenIds, ids);
  assert.equal(stats.loopRollbackMode, rollback);
  const attempts = stats.speculationAttempts ?? 0, accepted = stats.speculationAccepted ?? 0;
  const metrics = scoreDecode({ passes, width, promptTokens: ids.length, tokenIds, attempts, accepted, totalMs, ttftMs, decodeWallMs });
  if (ctx.mode === 'boat-lookup') {
    const history = [...ids, ...tokenIds];
    for (const pass of passes) {
      const context = history.slice(0, pass.startPos + 1);
      pass.lookupSource = locateLookupSource(context, pass.inputIds.slice(1));
    }
  }
  const keys = ctx.mode === 'decode-profile' ? [...counterNames, 'singleTokenLogitsSteps', 'singleTokenRecordMs',
    'singleTokenSubmitWaitMs', 'singleTokenLogitsMs', 'singleTokenReadbackWaitMs', 'singleTokenOrchestrationMs'] : counterNames;
  const counters = Object.fromEntries(keys.map(name => {
    const n = stats[name] ?? null;
    assert(n === null || Number.isFinite(n) && n >= 0, `Invalid ${name}`);
    return [name, n];
  }));
  const request = { type: 'decode-request', runIndex, workload, width, phase, position, rollback, inputSha256: hashJson(ids),
    promptTokens: ids.length, tokenIds, tokensSha256: hashJson(tokenIds), outputTokens: tokenIds.length,
    attempts, accepted, passes, totalMs, ttftMs, decodeWallMs, ...metrics, ...watch, counters,
    requestWallMsPerOutputToken: totalMs / tokenIds.length, decodeWallMsPerOutputToken: decodeWallMs / (tokenIds.length - 1),
    ...(profile ? { profile: { ...decodeProfile(stats, ctx.timestampQueries), ...diagnostic },
      arrivalIntervalsMs: arrivals.slice(1).map((time, index) => time - arrivals[index]) } : {}), memory: ctx.memory() };
  ctx.record(request);
  return request;
}

// GPU timestamps only cover the instrumented recorder's compute passes.
export function decodeProfile(stats, enabled) {
  const steps = [];
  for (const entry of stats.decodeProfileSteps ?? []) {
    const evidence = entry.recorderStats?.profile;
    if (!enabled || evidence?.status !== 'complete' || !evidence.measuredPasses || !entry.timings) continue;
    assert.equal(evidence.unmeasuredPasses, 0);
    for (const duration of Object.values(entry.timings)) assert(Number.isFinite(duration) && duration >= 0);
    steps.push({ step: entry.step ?? entry.stepStart, count: entry.stepCount ?? 1,
      measuredPasses: evidence.measuredPasses, byLabelMs: entry.timings });
  }
  return { timestampQuery: enabled, status: steps.length ? 'observed' : 'unavailable',
    gpuTimeDecodeMs: steps.length ? positive(stats.gpuTimeDecodeMs, 'profiled GPU duration') : null, steps };
}

export function checkSpans(spans, count, width) {
  const expected = [];
  for (let pos = 0; pos < count; pos += width) expected.push([pos, Math.min(width, count - pos)]);
  assert.deepEqual(spans, expected, 'Observed prefill chunks differ from the requested shape');
}

async function prefillOnly(ctx, phase) {
  const { pipeline, runIndex, longIds, prefillChunk, hashJson } = ctx;
  ctx.setMode('delta');
  pipeline.reset();
  const spans = [];
  ctx.checkHost();
  const before = ctx.watch();
  const start = performance.now();
  const snapshot = await pipeline.prefillWithLogits('', { ...ctx.greedy, inputIds: longIds,
    _onAfterLoopSlotKVWrite: ctx.guarded((step, span) => {
      if (step.stateSlotId === 0) spans.push([span.startPos, span.numTokens]);
    }) });
  try {
    const wallMs = positive(performance.now() - start, 'prefill API wallMs');
    const watch = watchResult(ctx, before);
    checkSpans(spans, longIds.length, prefillChunk);
    assert.deepEqual(snapshot.tokens, longIds);
    assert.equal(snapshot.seqLen, longIds.length);
    const logits = snapshot.logits;
    assert(logits instanceof Float32Array && logits.length === pipeline.modelConfig.vocabSize);
    assert(logits.every(Number.isFinite), 'Nonfinite prefill logits');
    let greedyToken = 0;
    for (let i = 1; i < logits.length; i++) if (logits[i] > logits[greedyToken]) greedyToken = i;
    const logitsSha256 = createHash('sha256').update(logits).digest('hex');
    const prefillMs = positive(snapshot.phase.prefillMs, 'prefillMs');
    ctx.record({ type: 'prefill-request', runIndex, workload: '1000', phase, rollback: 'delta', prefillChunk,
      spans, promptTokens: longIds.length, inputSha256: hashJson(longIds), greedyToken, logitsSha256,
      outputTokens: 0, wallMs, prefillMs, throughputTokensPerSecond: positive(longIds.length * 1000 / prefillMs, 'prefill throughput'),
      ...watch, memory: ctx.memory() });
    return greedyToken;
  } finally { snapshot.cache.destroy(); }
}

// Only committed rows are observable. Unwritten capacity and driver padding can contain other bytes.
async function committedState(ctx, perBuffer = false) {
  const { kvCache, loopSession, currentSeqLen } = ctx.pipeline.generator._state;
  const digest = createHash('sha256');
  const slots = [];
  let bytes = 0;
  const bufferDigests = {};
  const hashBuffer = async (name, buffer, size) => {
    const part = perBuffer ? createHash('sha256') : null;
    for (let offset = 0; offset < size; offset += 4 * 1024 ** 2) {
      ctx.checkHost();
      const count = Math.min(4 * 1024 ** 2, size - offset);
      const data = await ctx.pool.readBufferSlice(buffer, offset, count);
      assert.equal(data.byteLength, count);
      const chunk = new Uint8Array(data);
      digest.update(chunk);
      part?.update(chunk);
      bytes += count;
    }
    if (part) bufferDigests[name] = part.digest('hex');
  };
  for (const [slot, layer] of kvCache.layers.entries()) {
    const spec = kvCache.layerSpecs[slot];
    slots.push([slot, layer.seqLen]);
    const size = Math.min(spec.capacityTokens, layer.seqLen) * spec.bytesPerToken;
    await hashBuffer(`slot.${slot}.keys`, layer.keysGPU, size);
    await hashBuffer(`slot.${slot}.values`, layer.valuesGPU, size);
  }
  for (const kind of LOOP_CONV_BUFFER_KINDS) {
    const buffer = loopSession.getBuffer(kind);
    await hashBuffer(`conv.${kind}`, buffer, buffer.size);
  }
  return { currentSeqLen, kvSeqLen: kvCache.currentSeqLen, kvTotalTokensSeen: kvCache.totalTokensSeen, slotSeqLens: [...loopSession.slotSeqLens],
    slots, bytes, sha256: digest.digest('hex'), ...(perBuffer ? { bufferDigests } : {}) };
}

async function forcedRejection(ctx) {
  const { pipeline, wrapIds, greedy } = ctx;
  const generator = pipeline.generator, state = generator._state;
  const cursor = 1022;
  assert.equal(pipeline.modelConfig.slidingWindow, 1024);
  assert.equal(wrapIds.length, cursor + 1);
  const reset = async (rollback) => {
    ctx.setMode(rollback);
    pipeline.reset();
    await ctx.prefillKV(wrapIds.slice(0, cursor));
    assert.equal(state.currentSeqLen, cursor);
    return resolveGenerateOptions(state, { ...greedy, _loopRollbackMode: rollback, repetitionPenalty: 1,
      maxTokens: 8, speculation: null });
  };
  const advance = async (ids, opts, length) => {
    const context = [...ids], tokens = [];
    for (let i = 0; i < length; i++) {
      const { logits } = await pipeline.decodeStepLogits(context, { ...greedy, repetitionPenalty: 1, _loopRollbackMode: opts._loopRollbackMode });
      const next = generator._sampleNextTokenFromLogits(logits, context, opts);
      context.push(next); tokens.push(next);
    }
    return tokens;
  };
  const ordinary = await advance(wrapIds, await reset('full'), 7);
  const proposed = ordinary.slice(0, 4);
  proposed[2] = (proposed[2] + 1) % pipeline.modelConfig.vocabSize;
  let control;
  for (const rollback of ['full', 'delta']) {
    const opts = await reset(rollback);
    const before = ctx.watch();
    const { result, passes } = await traceTargetPasses(generator, ctx.pool,
      () => verifySpeculativeTokens(generator, wrapIds, proposed, opts, undefined, () => false));
    assert.equal(result.accepted, 2);
    assert.deepEqual(result.tokens, ordinary.slice(0, 3));
    assert.equal(passes.length, 1);
    const [pass] = passes;
    assert.equal(pass.startPos, cursor);
    assert.equal(pass.targetRows, 5);
    assert.equal(pass.replay.startPos, cursor);
    assert.equal(pass.replay.inputIds.length, 3);
    assert.equal(state.currentSeqLen, cursor + 3);
    assert.equal(state.kvCache.currentSeqLen, cursor + 3);
    assert(state.loopSession.slotSeqLens.every(n => n === cursor + 3));
    assert.equal(state.loopSequenceCorrupted, false);
    assert.equal(state.stats.loopRollbackMode, rollback);
    const snapshot = await committedState(ctx);
    const continuation = await advance([...wrapIds, ...result.tokens], opts, ordinary.length - result.tokens.length);
    assert.deepEqual([...result.tokens, ...continuation], ordinary);
    if (control) assert.deepEqual(snapshot, control, 'Forced rejection produced different committed state from full checkpoint');
    else control = snapshot;
    ctx.record({ type: 'forced-rejection', runIndex: ctx.runIndex, rollback, cursor, window: 1024, proposed,
      accepted: result.accepted, tokens: result.tokens, ordinary, continuation, passes, snapshot, ...watchResult(ctx, before), pass: true });
  }
}

// Reuse the production full snapshot as an untimed starting checkpoint. Each candidate
// runs delta verification, including rollback and replay when the injected first token is wrong.
async function controlledCosts(ctx, workload, ids, ordinary, widths) {
  const { pipeline, pool, runIndex, greedy } = ctx;
  const generator = pipeline.generator, state = generator._state;
  ctx.setMode('delta');
  pipeline.reset();
  await ctx.prefillKV(ids);
  const opts = resolveGenerateOptions(state, { ...greedy, repetitionPenalty: 1, maxTokens: 8, speculation: null });
  const context = [...ids, ordinary[0]];
  const cursor = state.currentSeqLen, decodeSteps = state.decodeStepCount;
  assert.equal(cursor, ids.length);
  const kv = await state.kvCache.captureRingSnapshot();
  let conv;
  try {
    conv = await state.loopSession.snapshot();
    const outcomes = runIndex === 1 ? ['first-rejected', 'all-accepted'] : ['all-accepted', 'first-rejected'];
    for (const width of widths.filter(n => n > 0)) {
      for (const outcome of outcomes) {
        await state.kvCache.restoreRingSnapshot(kv);
        await state.loopSession.restore(conv);
        state.currentSeqLen = cursor;
        state.decodeStepCount = decodeSteps;
        ctx.checkHost();
        const proposal = ordinary.slice(1, width + 1);
        const reject = outcome === 'first-rejected';
        if (reject) proposal[0] = (proposal[0] + 1) % pipeline.modelConfig.vocabSize;
        const before = ctx.watch();
        const { result, passes } = await traceTargetPasses(generator, pool, async () => {
          const start = performance.now();
          const output = await verifySpeculativeTokens(generator, context, proposal, opts, undefined, () => false);
          return { ...output, verifyWallMs: positive(performance.now() - start, 'completed verification time') };
        });
        const watch = watchResult(ctx, before);
        assert.equal(result.accepted, reject ? 0 : width);
        assert.deepEqual(result.tokens, ordinary.slice(1, result.accepted + 2));
        assert.equal(passes.length, 1);
        assert.equal(passes[0].startPos, cursor);
        assert.equal(passes[0].targetRows, width + 1);
        assert.equal(passes[0].replay?.inputIds.length ?? 0, reject ? 1 : 0);
        ctx.record({ type: 'controlled-verify-cost', runIndex, workload, width, outcome, rollback: 'delta',
          inputSha256: ctx.hashJson(ids), promptTokens: ids.length, cursor, proposal, ...result, passes, ...watch });
      }
    }
  } finally {
    try { if (conv) state.loopSession.releaseSnapshot(conv); }
    finally { state.kvCache.releaseRingSnapshot(kv); }
  }
}

export async function runInklingExperiment(ctx) {
  const { mode, runIndex } = ctx;
  assert.equal(ctx.longIds.length, 1000);
  if (mode === 'holdout') {
    await runHoldout(ctx);
  } else if (mode === 'execution-receipt') {
    const { runInklingExecutionReceipt } = await import('./inkling-execution-receipt.js');
    await runInklingExecutionReceipt(ctx);
  } else if (mode === 'kernel-profile') {
    const { runInklingKernelProfile } = await import('./inkling-kernel-profile.js');
    await runInklingKernelProfile(ctx);
  } else if (mode === 'boat-lookup') {
    await runBoatLookup(ctx, decode);
  } else if (mode === 'chunk-oracle' || mode === 'chunk-parity') {
    await runChunkComparison(ctx, { watchResult, checkSpans, replaceMethod });
  } else if (mode === 'verify-acceptance') {
    await runInklingAcceptance(ctx, { traceTargetPasses, committedState, replaceMethod, watchResult });
  } else if (mode === 'prefill-only') {
    const warm = await prefillOnly(ctx, 'warmup');
    assert.equal(await prefillOnly(ctx, 'measured'), warm);
  } else {
    if (mode === 'verify-correctness') await forcedRejection(ctx);
    const widths = mode === 'decode-profile' ? [0] : [[0, 1, 2, 4], [2, 4, 0, 1], [4, 2, 1, 0]][runIndex];
    const workloads = [['short', ctx.shortIds], ['1000', ctx.longIds]];
    if (runIndex === 1) workloads.reverse();
    for (const [workload, ids] of workloads) {
      let reference;
      if (mode === 'verify-correctness') reference = (await decode(ctx, workload, ids, 0, 'full', 'control', 0)).tokenIds;
      const phases = mode === 'verify-correctness' ? ['correctness'] : ['warmup', 'measured'];
      for (const phase of phases) {
        for (const [position, width] of widths.entries()) {
          const { tokenIds: tokens } = await decode(ctx, workload, ids, width, 'delta', phase, position);
          if (reference) assert.deepEqual(tokens, reference, `${workload} width ${width} token mismatch`);
          else reference = tokens;
        }
      }
      if (mode === 'verify-timing') await controlledCosts(ctx, workload, ids, reference, widths);
    }
  }
  ctx.record({ type: 'experiment-complete', mode, runIndex, pass: true });
}
