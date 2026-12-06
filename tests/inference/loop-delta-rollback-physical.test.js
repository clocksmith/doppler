// Delta rollback against the full-snapshot oracle on the tiny Inkling 2 fixture
// (24 layers, 48 loop slots, 40 rings of 4 rows, 8 full caches).
//
// Every case runs a failing or aborted sequence transaction, then compares the restored
// KV rings, full caches, conv history and counters byte for byte with the state before it,
// and checks that the following tokens match a control that never took the failed branch.
// Cases: decode failure across ring wrap, multi-token prefill that wraps every ring,
// a prefill longer than the ring window, repeated writes to one slot in one transaction,
// abort (cancellation), rejected verification after 0, some and all proposed tokens,
// clean commit, a write outside the declared positions, poisoning when the restore fails,
// release of the journal and shadow buffers, and chunked prefillKVOnly failing in a later chunk.
import assert from 'node:assert/strict';
import { createInkling2TinyPipeline } from '../helpers/inkling2-tiny-pipeline.js';
import { withLoopSequenceTransaction } from '../../src/inference/pipelines/text/loop/loop-transaction.js';
import { LOOP_CONV_BUFFER_KINDS } from '../../src/inference/pipelines/text/loop/loop-session.js';
import { getRowJournalBufferBytes } from '../../src/inference/kv-cache/mixed-row-journal.js';

const {
  fixture, state, generator, baseOpts, allocatedBuffers, resetSequence, device, argmax,
} = await createInkling2TinyPipeline();
const tokens = fixture.tokens;
const kv = state.kvCache;
const WINDOW = 4;

async function readBuffer(buffer) {
  const staging = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const bytes = new Uint8Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  return bytes;
}

// Every byte rollback must restore. Full-cache rows past seqLen are never read and may differ.
async function captureState() {
  const slots = [];
  for (let slotId = 0; slotId < kv.numLayers; slotId += 1) {
    const spec = kv.layerSpecs[slotId];
    const layer = kv.layers[slotId];
    const validBytes = spec.layout === 'ring' ? spec.capacityBytes : layer.seqLen * spec.bytesPerToken;
    slots.push({
      seqLen: layer.seqLen,
      keys: (await readBuffer(layer.keysGPU)).subarray(0, validBytes),
      values: (await readBuffer(layer.valuesGPU)).subarray(0, validBytes),
    });
  }
  const conv = {};
  for (const kind of LOOP_CONV_BUFFER_KINDS) conv[kind] = await readBuffer(state.loopSession.getBuffer(kind));
  return {
    slots,
    conv,
    loopSeqLens: [...state.loopSession.slotSeqLens],
    currentSeqLen: state.currentSeqLen,
    decodeStepCount: state.decodeStepCount,
    kvSeqLen: kv.currentSeqLen,
    kvSeen: kv.totalTokensSeen,
  };
}

function assertSameState(actual, expected, label) {
  assert.equal(actual.currentSeqLen, expected.currentSeqLen, `${label}: currentSeqLen`);
  assert.equal(actual.decodeStepCount, expected.decodeStepCount, `${label}: decodeStepCount`);
  assert.equal(actual.kvSeqLen, expected.kvSeqLen, `${label}: kv currentSeqLen`);
  assert.equal(actual.kvSeen, expected.kvSeen, `${label}: kv totalTokensSeen`);
  assert.deepEqual(actual.loopSeqLens, expected.loopSeqLens, `${label}: loop slot seqLens`);
  for (let slotId = 0; slotId < expected.slots.length; slotId += 1) {
    const a = actual.slots[slotId];
    const e = expected.slots[slotId];
    assert.equal(a.seqLen, e.seqLen, `${label}: slot ${slotId} seqLen`);
    assert.ok(Buffer.from(a.keys).equals(Buffer.from(e.keys)), `${label}: slot ${slotId} keys differ`);
    assert.ok(Buffer.from(a.values).equals(Buffer.from(e.values)), `${label}: slot ${slotId} values differ`);
  }
  for (const kind of LOOP_CONV_BUFFER_KINDS) {
    assert.ok(Buffer.from(actual.conv[kind]).equals(Buffer.from(expected.conv[kind])), `${label}: conv ${kind} differs`);
  }
}

const failAfterSlot = (slotId, message) => (step) => {
  if (step.stateSlotId === slotId) throw new Error(message);
};

// Greedy tokens and last logits after decoding positions [from, to) with the fixture's inputs.
async function decodeTail(from, to, mode) {
  const out = [];
  let logits = null;
  for (let pos = from; pos < to; pos += 1) {
    ({ logits } = await generator.decodeStepLogits(tokens.slice(0, pos + 1), { ...baseOpts, _loopRollbackMode: mode }));
    out.push(argmax(logits));
  }
  return { tokens: out, logits };
}

async function prefill(count, mode) {
  resetSequence();
  return generator._prefillInputIdsToLogits(tokens.slice(0, count), { ...baseOpts, _loopRollbackMode: mode });
}

const report = { cases: [] };

for (const mode of ['full', 'delta']) {
  const modeOpts = { ...baseOpts, _loopRollbackMode: mode };

  // Control: prefill 5, decode 5..9. Every later sequence must reproduce these logits.
  await prefill(5, mode);
  const control = await decodeTail(5, 10, mode);

  // 1. Decode failure after the first slot write, at a position that wraps the rings (pos 7 -> row 3, then 8 -> row 0).
  for (const pos of [7, 8]) {
    await prefill(pos, mode);
    const before = await captureState();
    state.stats = {};
    await assert.rejects(
      generator.decodeStepLogits(tokens.slice(0, pos + 1), { ...modeOpts, _onAfterLoopSlotKVWrite: failAfterSlot(20, 'injected decode failure') }),
      /injected decode failure/
    );
    assertSameState(await captureState(), before, `${mode} decode failure at pos ${pos}`);
    report.cases.push({ mode, case: `decode-failure-pos-${pos}`, journalBytes: state.stats.loopSnapshotBytes, restoreMs: state.stats.loopRollbackRestoreMs ?? null });
    const tail = await decodeTail(pos, 10, mode);
    assert.deepEqual(tail.tokens, control.tokens.slice(pos - 5), `${mode}: tokens after rollback at pos ${pos}`);
  }

  // 2. Multi-token prefill that wraps the rings (3 tokens from pos 3: rows 3,0,1) and one longer
  //    than the window (6 tokens from pos 2). 'mid': the failure lands while the step is being
  //    recorded, before its writes reach the GPU. 'after': the step completes and runs, then its
  //    transaction fails, so every written row must come back from the journal.
  for (const [start, count] of [[3, 3], [2, 6]]) {
    for (const when of ['mid', 'after']) {
      await prefill(start, mode);
      const before = await captureState();
      await assert.rejects(
        when === 'mid'
          ? generator._prefill(tokens.slice(start, start + count), { ...modeOpts, _onAfterLoopSlotKVWrite: failAfterSlot(47, 'injected prefill failure') })
          : withLoopSequenceTransaction(state, modeOpts, async (scoped) => {
            await generator._prefill(tokens.slice(start, start + count), scoped);
            throw new Error('injected prefill failure');
          }, { tokens: count }),
        /injected prefill failure/
      );
      assertSameState(await captureState(), before, `${mode} prefill [${start}, ${start + count}) ${when} failure`);
      await generator._prefill(tokens.slice(start, 5), modeOpts);
      const tail = await decodeTail(5, 10, mode);
      assert.deepEqual(tail.tokens, control.tokens, `${mode}: tokens after ${when} prefill rollback [${start}, ${start + count})`);
    }
  }

  // 3. Repeated writes to the same rows inside one transaction: a nested prefill then a decode,
  //    both inside one outer transaction declared for 2 tokens, rolled back together.
  {
    await prefill(6, mode);
    const before = await captureState();
    await assert.rejects(
      withLoopSequenceTransaction(state, modeOpts, async (scoped) => {
        await generator._prefill(tokens.slice(6, 7), scoped);
        state.currentSeqLen = 6; // rewind and write row 2 of every ring a second time
        await generator._prefill(tokens.slice(6, 8), scoped);
        throw new Error('injected after repeated writes');
      }, { tokens: 2 }),
      /injected after repeated writes/
    );
    assertSameState(await captureState(), before, `${mode} repeated writes`);
  }

  // 4. Cancellation: abort fires after a ring write; the step must roll back and report the abort.
  //    Public step calls do not forward a signal (generate() checks it between tokens), so the
  //    abort is delivered through the transaction's own options, the path a mid-step cancel takes.
  {
    await prefill(7, mode);
    const before = await captureState();
    const controller = new AbortController();
    await assert.rejects(
      withLoopSequenceTransaction(state, { ...modeOpts, signal: controller.signal }, (scoped) => (
        generator._prefill(tokens.slice(7, 8), {
          ...scoped,
          _onAfterLoopSlotKVWrite: (step) => { if (step.stateSlotId === 10) controller.abort(new Error('cancelled by caller')); },
        })
      ), { tokens: 1 }),
      (error) => error?.name === 'AbortError' || /cancelled by caller/.test(String(error))
    );
    assertSameState(await captureState(), before, `${mode} cancellation`);
  }

  // 5. Rejected verification: verify K = 3 proposed tokens as one completed 3-token step from
  //    pos 6 (rows 2,3,0: wraps), reject after accepting j of them, then replay the j accepted
  //    tokens. Accepting all 3 commits with no rollback.
  for (const accepted of [0, 1, 3]) {
    await prefill(6, mode);
    const before = await captureState();
    if (accepted < 3) {
      await assert.rejects(
        withLoopSequenceTransaction(state, modeOpts, async (scoped) => {
          await generator._prefill(tokens.slice(6, 9), scoped);
          throw new Error('verification rejected');
        }, { tokens: 3 }),
        /verification rejected/
      );
      assertSameState(await captureState(), before, `${mode} rejected after ${accepted}`);
      if (accepted > 0) await generator._prefill(tokens.slice(6, 6 + accepted), modeOpts);
    } else {
      await generator._prefill(tokens.slice(6, 9), modeOpts);
    }
    assert.equal(state.currentSeqLen, 6 + accepted);
    const tail = await decodeTail(6 + accepted, 10, mode);
    assert.deepEqual(tail.tokens, control.tokens.slice(1 + accepted), `${mode}: tokens after accepting ${accepted} of 3`);
  }

  // 6. Clean commit leaves no journal window open: the next step may write the next position.
  {
    await prefill(5, mode);
    await generator.decodeStepLogits(tokens.slice(0, 6), modeOpts);
    assert.equal(kv._journalWindow, null, `${mode}: journal window closed after commit`);
    await generator.decodeStepLogits(tokens.slice(0, 7), modeOpts);
  }
}

// 7. Delta and full produce identical state after identical failed steps.
{
  const states = {};
  for (const mode of ['full', 'delta']) {
    await prefill(6, mode);
    await assert.rejects(
      generator.decodeStepLogits(tokens.slice(0, 7), { ...baseOpts, _loopRollbackMode: mode, _onAfterLoopSlotKVWrite: failAfterSlot(33, 'x') }),
      /x/
    );
    await generator.decodeStepLogits(tokens.slice(0, 7), { ...baseOpts, _loopRollbackMode: mode });
    states[mode] = await captureState();
  }
  assertSameState(states.delta, states.full, 'delta vs full after a failed and repeated step');
}

// 12. prefillKVOnly runs the generate path's token chunks: the ring cap (4 rows) with no chunk
//     size set, then a configured size of 2. A failure in the last chunk restores the state at
//     that chunk's start, earlier chunks stay committed, and continuing from there matches a
//     prefill that never failed.
{
  const session = state.runtimeConfig.inference.session;
  for (const mode of ['full', 'delta']) {
    for (const chunkSize of [null, 2]) {
      session.prefillTokenChunkSize = chunkSize;
      const label = `${mode} prefillKVOnly chunk ${chunkSize ?? 'ring cap'}`;
      const expectedSpans = chunkSize === null ? [[0, 4], [4, 3]] : [[0, 2], [2, 2], [4, 2], [6, 1]];
      const kvOnly = async (ids, hook = null) => (await generator.prefillKVOnly('', {
        ...baseOpts, inputIds: ids, useChatTemplate: false, _loopRollbackMode: mode, _onAfterLoopSlotKVWrite: hook,
      })).cache.destroy();
      await prefill(7, mode);
      const control = await decodeTail(7, 10, mode);

      const spans = [];
      resetSequence();
      await kvOnly(tokens.slice(0, 7), (step, span) => {
        if (step.stateSlotId === 0) spans.push([span.startPos, span.numTokens]);
      });
      assert.deepEqual(spans, expectedSpans, `${label}: chunk spans`);
      assert.deepEqual((await decodeTail(7, 10, mode)).tokens, control.tokens, `${label}: tokens after chunked prefill`);

      const [failStart] = expectedSpans.at(-1);
      await prefill(failStart, mode);
      const atChunkStart = await captureState();
      resetSequence();
      await assert.rejects(kvOnly(tokens.slice(0, 7), (step, span) => {
        if (step.stateSlotId === 47 && span.startPos === failStart) throw new Error('injected chunk failure');
      }), /injected chunk failure/);
      assertSameState(await captureState(), atChunkStart, `${label}: failed last chunk`);
      assert.equal(state.loopSequenceCorrupted, false, `${label}: not poisoned`);
      await kvOnly(tokens.slice(failStart, 7));
      assert.deepEqual((await decodeTail(7, 10, mode)).tokens, control.tokens, `${label}: tokens after resuming at the chunk start`);
      report.cases.push({ mode, case: `prefill-kv-only-chunk-${chunkSize ?? 'ring-cap'}`, spans });
    }
  }
  session.prefillTokenChunkSize = null;
}

// 8. A write outside the declared positions is refused before it is recorded, and rolled back.
{
  await prefill(5, 'delta');
  const before = await captureState();
  await assert.rejects(
    withLoopSequenceTransaction(state, { ...baseOpts, _loopRollbackMode: 'delta' }, async (scoped) => (
      generator._prefill(tokens.slice(5, 7), scoped)
    ), { tokens: 1 }),
    /outside the row journal/
  );
  assertSameState(await captureState(), before, 'undeclared write');
  assert.equal(state.loopSequenceCorrupted, false);
}

// 9. Delta without a declared token count fails before touching state.
await assert.rejects(
  withLoopSequenceTransaction(state, { _loopRollbackMode: 'delta' }, async () => 'unreached'),
  /needs the transaction's token count/
);

// 10. A failed restore poisons the session in delta mode as in full mode.
{
  await prefill(5, 'delta');
  await assert.rejects(
    generator.decodeStepLogits(tokens.slice(0, 6), {
      ...baseOpts,
      _loopRollbackMode: 'delta',
      _simulateLoopRollbackFailure: true,
      _onAfterLoopSlotKVWrite: failAfterSlot(0, 'unrecoverable'),
    }),
    /session poisoned and refuses reuse/i
  );
  assert.equal(state.loopSequenceCorrupted, true);
  assert.equal(kv._journalWindow, null, 'journal window closed after a poisoned rollback');
}

// 11. Memory: delta keeps one journal buffer (decode-sized after a long prefill) and one shadow set; destroy releases both.
const journalBytes = getRowJournalBufferBytes(kv);
const ringBytes = kv.getSlotGeometrySummary().ringCapacityBytes;
const decodeJournal = report.cases.find((c) => c.mode === 'delta' && c.case === 'decode-failure-pos-7').journalBytes;
const fullDecode = report.cases.find((c) => c.mode === 'full' && c.case === 'decode-failure-pos-7').journalBytes;
assert.ok(decodeJournal < fullDecode, `delta decode copy ${decodeJournal} B must be below full ${fullDecode} B`);
assert.ok(state.loopSession.shadowBuffers, 'delta allocated the conv shadow');
state.loopSession.destroy();
kv.destroy();
assert.equal(getRowJournalBufferBytes(kv), 0, 'journal buffer released on destroy');
assert.equal(state.loopSession.shadowBuffers, null, 'shadow released on destroy');
state.decodeBuffers.release();
for (const b of allocatedBuffers) b.destroy();

console.log(JSON.stringify({
  test: 'loop-delta-rollback-physical',
  window: WINDOW,
  ringBytes,
  journalBufferBytes: journalBytes,
  decodeCopyBytes: { full: fullDecode, delta: decodeJournal },
  cases: report.cases,
}));
console.log('loop-delta-rollback-physical.test: passed');
process.exit(0);
