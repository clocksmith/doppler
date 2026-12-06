import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { LOOP_CONV_BUFFER_KINDS } from '../src/inference/pipelines/text/loop/loop-session.js';
import { resolveGenerateOptions } from '../src/inference/pipelines/text/generator/session/generator-runtime.js';
import { verifySpeculativeTokens } from '../src/inference/pipelines/text/generator/session/speculative-runtime.js';

export function compareLogits(actual, reference) {
  assert(actual instanceof Float32Array && reference instanceof Float32Array && actual.length > 0);
  assert.equal(actual.length, reference.length);
  let changed = 0, maxAbs = 0, squaredError = 0;
  for (let i = 0; i < actual.length; i++) {
    const diff = Math.abs(actual[i] - reference[i]);
    assert(Number.isFinite(diff), 'Nonfinite logit in sequential comparison');
    if (diff) changed++;
    maxAbs = Math.max(maxAbs, diff);
    squaredError += diff * diff;
  }
  return { entries: actual.length, changed, maxAbs, rmse: Math.sqrt(squaredError / actual.length) };
}

export function compareState(actual, reference) {
  const { bufferDigests, sha256, ...metadata } = actual;
  const { bufferDigests: referenceDigests, sha256: referenceHash, ...referenceMetadata } = reference;
  assert.deepEqual(Object.keys(bufferDigests), Object.keys(referenceDigests));
  const sameMetadata = JSON.stringify(metadata) === JSON.stringify(referenceMetadata);
  const changedBuffers = Object.keys(bufferDigests).filter(key => bufferDigests[key] !== referenceDigests[key]);
  assert.equal(sha256 === referenceHash, changedBuffers.length === 0);
  return { sha256, referenceSha256: referenceHash, bytes: metadata.bytes, sameMetadata, sameBytes: !changedBuffers.length, changedBuffers,
    ...(sameMetadata ? {} : { metadata, referenceMetadata }) };
}

// At cursor 1022 a three-input commit replaces physical row 0. Only the following
// ordinary input may replace row 1. Hash those exact ranges independently of new logits.
async function ringFront(ctx) {
  const { kvCache } = ctx.pipeline.generator._state;
  const rows = [{}, {}];
  for (const [slot, spec] of kvCache.layerSpecs.entries()) {
    if (spec.layout !== 'ring') continue;
    assert.equal(spec.capacityTokens, 1024);
    ctx.checkHost();
    for (const key of ['keysGPU', 'valuesGPU']) {
      const data = await ctx.pool.readBufferSlice(kvCache.layers[slot][key], 0, 2 * spec.bytesPerToken);
      assert.equal(data.byteLength, 2 * spec.bytesPerToken);
      for (let row = 0; row < 2; row++) {
        const bytes = new Uint8Array(data, row * spec.bytesPerToken, spec.bytesPerToken);
        rows[row][`${slot}.${key}`] = createHash('sha256').update(bytes).digest('hex');
      }
    }
  }
  assert(Object.keys(rows[0]).length > 0, 'No ring slots to qualify');
  return rows;
}

export function ringTransition(committedInputs, before, committed, next, cleanCommitted, cleanNext) {
  assert([2, 3].includes(committedInputs));
  const changed = (a, b) => {
    assert.deepEqual(Object.keys(a), Object.keys(b));
    return Object.keys(a).filter(key => a[key] !== b[key]);
  };
  const changes = (a, b) => [changed(a[0], b[0]), changed(a[1], b[1])];
  const atCommit = changes(before, committed), atNext = changes(committed, next);
  const vsCleanCommit = changes(cleanCommitted, committed), vsCleanNext = changes(cleanNext, next);
  // Untouched values must retain exact old bytes and agree with the sequential reference.
  // Newly computed K/V may differ numerically between multi-row and one-row arithmetic.
  const pass = committedInputs === 2
    ? !atCommit[0].length && !atCommit[1].length && !vsCleanCommit[0].length && !vsCleanCommit[1].length
      && atNext[0].length > 0 && !atNext[1].length && !vsCleanNext[1].length
    : atCommit[0].length > 0 && !atCommit[1].length && !vsCleanCommit[1].length
      && !atNext[0].length && atNext[1].length > 0;
  const name = committedInputs === 2 ? 'two-input-commit-next-writes-row-zero' : 'three-input-commit-next-writes-row-one';
  return { name, committedInputs, before, committed, next, cleanCommitted, cleanNext,
    atCommit, atNext, vsCleanCommit, vsCleanNext, pass };
}

function identityMap() {
  const refs = new WeakMap();
  let next = 1;
  return (buffer) => {
    if (!buffer) return null;
    if (!refs.has(buffer)) refs.set(buffer, next++);
    return refs.get(buffer);
  };
}

// Track identities from the allocator that the model actually calls. A pooled temporary, a
// retained rollback buffer, and a decode bind-group reserve have different lifetimes.
export function observeReuse(ctx, replaceMethod) {
  const { pool, pipeline } = ctx, state = pipeline.generator._state;
  const identify = identityMap(), acquisitions = new Map(), slots = [];
  let phase = null;
  const acquire = pool.acquire;
  const undo = replaceMethod(pool, 'acquire', function (size, usage, label) {
    const buffer = acquire.call(this, size, usage, label);
    if (phase) {
      const ids = acquisitions.get(phase);
      const id = identify(buffer);
      if (!ids.has(id)) ids.set(id, { id, label, size });
    }
    return buffer;
  });
  return {
    close: undo,
    start(name) { phase = name; acquisitions.set(name, new Map()); },
    stop() { phase = null; },
    onSlot(step, span) {
      if (step.stateSlotId !== 0 || !phase) return;
      const cache = state.kvCache, session = state.loopSession;
      slots.push({ phase, start: span.startPos, rows: span.numTokens,
        journalWindow: cache._journalWindow ? { ...cache._journalWindow } : null,
        journalId: identify(cache._journalBuffer), journalCapacityBytes: cache._journalBuffer?.size ?? 0,
        convShadowIds: LOOP_CONV_BUFFER_KINDS.map(kind => identify(session.shadowBuffers?.[kind])),
        convLiveIds: LOOP_CONV_BUFFER_KINDS.map(kind => identify(session.getBuffer(kind))),
        decodeBindCachePresent: Boolean(session.decodeBindGroupCache), decodeReserveCount: session.decodeBufferReserve.length });
    },
    evidence() {
      const overlap = (from, to) => {
        const left = acquisitions.get(from), right = acquisitions.get(to);
        const shared = [...left].filter(([id]) => right.has(id));
        return { from, to, fromUnique: left.size, toUnique: right.size, shared: shared.length,
          examples: shared.slice(0, 6).map(([id, a]) => ({ id, fromLabel: a.label, fromBytes: a.size,
            toLabel: right.get(id).label, toBytes: right.get(id).size })) };
      };
      return { slots, generalPool: [overlap('target', 'replay'), overlap('target', 'next'), overlap('replay', 'next')] };
    },
  };
}

// Capture one clean sequential path, then drive exactly the same proposed tokens through both
// rollback implementations. Full-vs-delta uses identical shapes; sequential uses one-row steps.
export async function runInklingAcceptance(ctx, { traceTargetPasses, committedState, replaceMethod, watchResult }) {
  const { pipeline, greedy, wrapIds } = ctx, generator = pipeline.generator, state = generator._state;
  const cursor = 1022, window = pipeline.modelConfig.slidingWindow;
  assert.equal(window, 1024);
  assert.equal(wrapIds.length, cursor + 1);
  const reset = async rollback => {
    ctx.setMode(rollback);
    pipeline.reset();
    await ctx.prefillKV(wrapIds.slice(0, cursor));
    assert.equal(state.currentSeqLen, cursor);
    return resolveGenerateOptions(state, { ...greedy, _loopRollbackMode: rollback, repetitionPenalty: 1, maxTokens: 8, speculation: null });
  };
  const ordinaryStep = async (history, opts, hook) => {
    const { logits } = await pipeline.decodeStepLogits(history, { ...greedy, _loopRollbackMode: opts._loopRollbackMode,
      repetitionPenalty: 1, _onAfterLoopSlotKVWrite: hook });
    return { logits, token: generator._sampleNextTokenFromLogits(logits, history, opts) };
  };
  const configured = pipeline.runtimeConfig.inference.session?.decodeLoop?.bindGroupReuse ?? null;
  const env = process.env.DOPPLER_LOOP_BIND_GROUP_REUSE ?? null;
  const orderedDecodeReuse = typeof configured === 'boolean' ? configured : env === '1' || env === 'true';
  ctx.record({ type: 'acceptance-policy', runIndex: ctx.runIndex, window, cursor, inputSha256: ctx.hashJson(wrapIds),
    bindGroupReuseConfig: configured, bindGroupReuseEnv: env, orderedDecodeReuse,
    verificationExecutor: 'prefill', subsequentExecutor: 'decodeStepLogits', kvDtype: state.kvCache.kvDtype,
    convKinds: LOOP_CONV_BUFFER_KINDS, ringSlots: state.kvCache.layerSpecs.filter(s => s.layout === 'ring').length });
  const history = [...wrapIds], oracle = [], snapshots = [], cleanFront = new Map();
  const opts = await reset('full');
  for (let i = 0; i < 7; i++) {
    const result = await ordinaryStep(history, opts, greedy._onAfterLoopSlotKVWrite);
    oracle.push(result);
    history.push(result.token);
    if (i < 4) snapshots.push(await committedState(ctx, true));
    if (i >= 1 && i <= 3) cleanFront.set(i + 1, await ringFront(ctx));
  }
  const ordinary = oracle.map(r => r.token);
  let allPass = true;
  for (const wanted of [0, 1, 2]) {
    const proposal = ordinary.slice(0, 3);
    proposal[wanted] = (proposal[wanted] + 1) % pipeline.modelConfig.vocabSize;
    let full;
    for (const rollback of ['full', 'delta']) {
      const opts = await reset(rollback);
      const startMemory = ctx.memory(), before = ctx.watch();
      const beforeFront = wanted >= 1 ? await ringFront(ctx) : null;
      const reuse = observeReuse(ctx, replaceMethod);
      const hook = ctx.guarded(reuse.onSlot);
      const captured = [], prefill = generator._prefill;
      const unhook = replaceMethod(generator, '_prefill', async function (ids, options) {
        reuse.start(options._returnAllLogits === true ? 'target' : 'replay');
        try { return await prefill.call(this, ids, options); } finally { reuse.stop(); }
      });
      let score, snapshot, next, usage, ring = null;
      try {
        score = await traceTargetPasses(generator, ctx.pool, () => verifySpeculativeTokens(generator, wrapIds, proposal, {
          ...opts, _onAfterLoopSlotKVWrite: hook, onLogits: row => captured.push(row),
        }, undefined, () => false));
        const committed = score.result.tokens.length;
        assert(committed >= 1 && committed <= 4);
        snapshot = await committedState(ctx, true);
        const committedFront = beforeFront ? await ringFront(ctx) : null;
        const current = [...wrapIds, ...score.result.tokens];
        next = [];
        for (let i = 0; i < 3; i++) {
          if (i === 0) reuse.start('next');
          try { next.push(await ordinaryStep(current, opts, hook)); } finally { reuse.stop(); }
          current.push(next[i].token);
          if (i === 0 && beforeFront && committedFront) {
            ring = ringTransition(wanted + 1, beforeFront, committedFront, await ringFront(ctx),
              cleanFront.get(wanted + 1), cleanFront.get(wanted + 2));
          }
        }
        // A divergent target may accept all three despite the intended rejection. Retain
        // the failure instead of calling that four-to-one path a replay.
        usage = score.passes[0]?.replay ? reuse.evidence() : null;
      } finally { unhook(); reuse.close(); }
      const { result, passes } = score, n = result.tokens.length;
      assert.equal(captured.length, n);
      const emitted = [...result.tokens, ...next.map(row => row.token)];
      const sequentialTokensMatch = emitted.every((token, i) => token === ordinary[i]);
      const sequentialState = compareState(snapshot, snapshots[n - 1]);
      const candidate = { snapshot, emitted, compared: [...captured, ...next.map(row => row.logits)] };
      const fullState = rollback === 'delta' ? compareState(snapshot, full.snapshot) : null;
      const fullTokensMatch = rollback === 'delta' ? JSON.stringify(emitted) === JSON.stringify(full.emitted) : null;
      const fullLogitsMatch = rollback === 'delta' ? candidate.compared.length === full.compared.length
        && candidate.compared.every((row, i) => compareLogits(row, full.compared[i]).changed === 0) : null;
      if (rollback === 'full') full = candidate;
      const [target, replay, subsequent] = usage?.slots ?? [];
      const observedShape = passes.length === 1 && target?.start === cursor && target.rows === 4
        && replay?.start === cursor && replay.rows === wanted + 1 && subsequent?.start === cursor + n && subsequent.rows === 1;
      const actualPolicy = usage?.slots.every(row => row.convLiveIds.every(Boolean) &&
        (orderedDecodeReuse || (!row.decodeBindCachePresent && row.decodeReserveCount === 0)));
      const deltaReuse = rollback === 'delta' && Boolean(usage) && usage.slots.every(row =>
        row.journalId && row.journalId === target.journalId && row.journalWindow?.start === row.start &&
        row.journalWindow?.end === row.start + row.rows && row.convShadowIds.every((id, i) => id && id === target.convShadowIds[i]));
      const pass = Boolean(result.accepted === wanted && observedShape && actualPolicy && sequentialTokensMatch
        && (wanted === 0 || ring?.pass) && sequentialState.sameMetadata && (rollback === 'full' || (fullState.sameMetadata && fullState.sameBytes && fullTokensMatch && fullLogitsMatch && deltaReuse)));
      ctx.record({ type: 'acceptance-case', runIndex: ctx.runIndex, rollback, wanted, cursor, window, proposal,
        accepted: result.accepted, targetTokens: result.tokens, subsequentTokens: next.map(r => r.token), ordinary,
        sequentialTokensMatch, sequentialState, sequentialLogits: candidate.compared.map((row, i) => compareLogits(row, oracle[i].logits)),
        fullState, fullTokensMatch, fullLogitsMatch, ring, passes, reuse: usage, deltaReuse, observedShape, pass,
        ...watchResult(ctx, before), startMemory, endMemory: ctx.memory() });
      allPass &&= pass;
    }
  }
  assert(allPass, 'One or more four-row acceptance cases failed; inspect the acceptance-case receipts');
}
