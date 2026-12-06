import assert from 'node:assert/strict';
import { getBufferPool, destroyBufferPool } from '../../src/memory/buffer-pool.js';
import { setDevice } from '../../src/gpu/device.js';
import { MixedGeometryKVCache } from '../../src/inference/kv-cache/mixed-geometry.js';
import { createDopplerConfig } from '../../src/config/schema/index.js';
import { PipelineState } from '../../src/inference/pipelines/text/state.js';
import { PipelineGenerator } from '../../src/inference/pipelines/text/generator/generator.js';
import { compileExecutionPlanState } from '../../src/inference/pipelines/text/execution/execution-plan.js';
import { lookupDraft, verifySpeculativeTokens } from '../../src/inference/pipelines/text/generator/session/speculative-runtime.js';
import { LoopSlotSession, LOOP_CONV_BUFFER_KINDS } from '../../src/inference/pipelines/text/loop/loop-session.js';
import { withLoopSequenceTransaction } from '../../src/inference/pipelines/text/loop/loop-transaction.js';

const start = 1022;
const windowSize = 1024;
const vocab = 97;
const context = Array.from({ length: start + 1 }, (_, i) => i % vocab);
const opts = { temperature: 0, _loopRollbackMode: 'delta' };
const controlOpts = { ...opts, _loopRollbackMode: 'full' };

const savedUsage = globalThis.GPUBufferUsage;
globalThis.GPUBufferUsage = { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8 };
const device = {
  features: new Set(), limits: { maxBufferSize: 1 << 24, maxStorageBufferBindingSize: 1 << 24 },
  createBindGroup() { throw new Error('The rollback fixture has no kernels.'); },
  createBuffer({ size, usage, label }) {
    return { size, usage, label, bytes: new Uint8Array(size), destroy() {} };
  },
  omitRestore: null,
  createCommandEncoder({ label } = {}) {
    const commands = [];
    return {
      clearBuffer(buffer, offset, size) {
        commands.push(() => buffer.bytes.fill(0, offset, offset + size));
      },
      copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
        assert.ok(srcOffset + size <= src.size && dstOffset + size <= dst.size);
        const skip = label === 'loop_row_journal_restore' && device.omitRestore?.(dst);
        commands.push(() => {
          if (!skip) { dst.bytes.set(src.bytes.subarray(srcOffset, srcOffset + size), dstOffset); return; }
          // Drop only the selected destination bytes, including when two rows share one copy.
          for (let i = 0; i < size; i++) {
            if (dstOffset + i < skip.start || dstOffset + i >= skip.end) dst.bytes[dstOffset + i] = src.bytes[srcOffset + i];
          }
        });
      },
      finish() { return commands; },
    };
  },
  queue: {
    submit(commandBuffers) { for (const commands of commandBuffers) for (const command of commands) command(); },
    async onSubmittedWorkDone() {},
  },
};

function makeTarget() {
  const kvCache = new MixedGeometryKVCache({
    numLayers: 2, layerTypes: ['sliding_attention', 'full_attention'],
    headDim: 1, numHeads: 1, maxSeqLen: 1056, kvDtype: 'f32', pageSize: 4,
    useGPU: true, slidingWindow: windowSize, slidingLayerLayout: 'ring',
  });
  const loopSession = new LoopSlotSession({ stateSlotCount: 2, hiddenSize: 1, kvWidth: 1, convKernelSize: 3 });
  const state = {
    modelConfig: { vocabSize: vocab, useMoE: true, executionSchedule: { kind: 'fixed-loop' } },
    linearAttentionRuntime: { layers: new Map() }, convLayerStates: new Map(),
    currentSeqLen: start, decodeStepCount: 0, kvCache, loopSession,
    // The measured lane leaves bindGroupReuse and its environment override unset (effective false).
    runtimeConfig: { inference: { session: { decodeLoop: { rollback: 'delta', bindGroupReuse: false } } } },
  };
  const seed = device.createBuffer({ size: start * 4 });
  for (let i = 0; i < seed.size; i++) seed.bytes[i] = (i + 11) % 251;
  for (let slot = 0; slot < kvCache.numLayers; slot++) kvCache.updateFromGPU(slot, seed, seed, 0, start);
  for (const [i, kind] of LOOP_CONV_BUFFER_KINDS.entries()) loopSession.getBuffer(kind).bytes.fill(i + 3);
  loopSession.slotSeqLens.fill(start);

  // Deterministic target logits depend on both overwritten ring rows and packed history.
  // The store, session, nested transaction, verifier, rollback and replay are production code.
  const target = {
    _state: state, calls: [], afterWrite: null,
    _sampleNextTokenFromLogits(row) { return row.indexOf(1); },
    _prefill(tokens, options) {
      return withLoopSequenceTransaction(state, options, () => {
        target.calls.push({ start: state.currentSeqLen, rows: tokens.length });
        const logits = new Float32Array(tokens.length * vocab);
        for (const [i, token] of tokens.entries()) {
          const pos = state.currentSeqLen;
          const ring = kvCache.layers[0];
          const conv = LOOP_CONV_BUFFER_KINDS.reduce((sum, kind) => sum + loopSession.getBuffer(kind).bytes[0], 0);
          const next = (token + pos + ring.keysGPU.bytes[0] + ring.valuesGPU.bytes[0]
            + ring.keysGPU.bytes[4] + ring.valuesGPU.bytes[4] + conv) % vocab;
          logits[i * vocab + next] = 1;
          const key = device.createBuffer({ size: 4 });
          const value = device.createBuffer({ size: 4 });
          key.bytes.fill(next + 1);
          value.bytes.fill(next + 2);
          for (let slot = 0; slot < kvCache.numLayers; slot++) kvCache.updateFromGPU(slot, key, value, pos, 1);
          for (const [j, kind] of LOOP_CONV_BUFFER_KINDS.entries()) {
            const bytes = loopSession.getBuffer(kind).bytes;
            for (let b = 0; b < bytes.length; b++) bytes[b] = (bytes[b] * 3 + token + pos + j + b) % 251;
          }
          state.currentSeqLen++;
          loopSession.slotSeqLens.fill(state.currentSeqLen);
        }
        target.afterWrite?.(target.calls.length);
        return logits;
      }, { tokens: tokens.length });
    },
    close() { kvCache.destroy(); loopSession.destroy(); },
  };
  return target;
}

function capture({ _state: state }) {
  const kv = state.kvCache, session = state.loopSession;
  return {
    cursors: [state.currentSeqLen, state.decodeStepCount, kv.currentSeqLen, kv.totalTokensSeen, ...session.slotSeqLens],
    layers: kv.layers.map((layer, i) => {
      const spec = kv.layerSpecs[i];
      const size = spec.layout === 'ring' ? spec.capacityBytes : layer.seqLen * spec.bytesPerToken;
      return [layer.seqLen, layer.keysGPU.bytes.slice(0, size), layer.valuesGPU.bytes.slice(0, size)];
    }),
    conv: LOOP_CONV_BUFFER_KINDS.map(kind => session.getBuffer(kind).bytes.slice()),
  };
}

async function ordinaryStep(target, token) {
  const row = await target._prefill([token], controlOpts);
  return target._sampleNextTokenFromLogits(row);
}

async function checkRejection(count, rejected, mode) {
  const target = makeTarget(), control = makeTarget();
  try {
    let input = context.at(-1);
    const expected = [];
    for (let i = 0; i <= rejected; i++) {
      input = await ordinaryStep(control, input);
      expected.push(input);
    }
    const proposal = Array.from({ length: count }, (_, i) => i < rejected ? expected[i] : (input + 1 + i) % vocab);
    const result = await verifySpeculativeTokens(target, context, proposal, { ...opts, _loopRollbackMode: mode }, undefined, () => false);
    assert.deepEqual(result, { tokens: expected, accepted: rejected });
    assert.deepEqual(target.calls, [{ start, rows: count + 1 }, { start, rows: rejected + 1 }]);
    assert.deepEqual(capture(target), capture(control), 'all ring rows, valid full rows and packed conv histories match ordinary execution');
    assert.equal(target._state.kvCache._journalWindow, null);
    assert.equal(await ordinaryStep(target, result.tokens.at(-1)), await ordinaryStep(control, input));
  } finally { target.close(); control.close(); }
}

// Physical row numbers refer to byte offsets within the ring allocation on this memory-backed device.
function ringRow(target, row) {
  const ring = target._state.kvCache.layers[0];
  return [ring.keysGPU, ring.valuesGPU].map(b => [...b.bytes.slice(row * 4, (row + 1) * 4)]);
}

async function checkFourInputs(accepted, fault = null) {
  const target = makeTarget(), control = makeTarget();
  const { kvCache, loopSession } = target._state;
  try {
    const physicalRows = [1022, 1023, 0, 1];
    const before = physicalRows.map(row => ringRow(target, row));
    const tentativeRows = [];
    const buffers = [];
    target.afterWrite = call => {
      if (call === 1) tentativeRows.push(...physicalRows.map(row => ringRow(target, row)));
      buffers.push({ journal: kvCache._journalBuffer, shadows: { ...loopSession.shadowBuffers } });
    };
    const expected = [];
    let carry = context.at(-1);
    for (let i = 0; i <= accepted; i++) { carry = await ordinaryStep(control, carry); expected.push(carry); }
    const drafts = Array.from({ length: 3 }, (_, i) => i < accepted ? expected[i] : (carry + 1 + i) % vocab);
    if (fault) {
      const buffer = fault.kind ? loopSession.getBuffer(fault.kind) : kvCache.layers[0][fault.field];
      const offset = fault.kind ? 0 : fault.row * 4;
      device.omitRestore = dst => dst === buffer ? { start: offset, end: fault.kind ? buffer.size : offset + 4 } : null;
    }
    // Inherit the fixed-loop delta setting, as the benchmark does for lookup target and replay.
    const result = await verifySpeculativeTokens(target, context, drafts, { temperature: 0 }, undefined, () => false);
    device.omitRestore = null;
    target.afterWrite = null;
    assert.deepEqual(result, { accepted, tokens: expected });
    const committed = accepted + 1;
    assert.deepEqual(target.calls, [{ start, rows: 4 }, { start, rows: committed }]);
    assert.equal(target._state.currentSeqLen, start + committed);
    const actualState = capture(target), controlState = capture(control);
    if (!fault) {
      for (const [i, row] of physicalRows.entries()) {
        assert.notDeepEqual(tentativeRows[i], before[i], `verification wrote ring row ${row}`);
        assert.deepEqual(ringRow(target, row), i < committed ? tentativeRows[i] : before[i], `committed ring row ${row}`);
      }
      for (const [i, kind] of LOOP_CONV_BUFFER_KINDS.entries()) {
        assert.deepEqual(actualState.conv[i], controlState.conv[i], `committed ${kind} history`);
      }
      assert.deepEqual(actualState, controlState);
      if (committed === 1) {
        assert.equal(buffers[0].journal.size, 4 * 4 * 2);
        assert.equal(buffers[1].journal, buffers[0].journal, 'one-row replay reused the four-row journal');
        for (const kind of LOOP_CONV_BUFFER_KINDS) assert.equal(buffers[1].shadows[kind], buffers[0].shadows[kind]);
        assert.equal(loopSession.decodeBindGroupCache, null);
        assert.deepEqual(loopSession.decodeBufferReserve, []);
      }
    } else {
      assert.notDeepEqual(actualState, controlState, 'the comparator must detect an intentionally omitted restore');
    }
    const generated = [], ordinary = [];
    let input = carry, referenceInput = carry;
    for (let i = 0; i < 4; i++) {
      input = await ordinaryStep(target, input);
      referenceInput = await ordinaryStep(control, referenceInput);
      generated.push(input); ordinary.push(referenceInput);
      if (!fault && accepted === 1 && i === 0) {
        // Two committed rows end at 1024. The first continuation replaces row 0 and still reads old row 1.
        assert.notDeepEqual(ringRow(target, 0), before[2]);
        assert.deepEqual(ringRow(target, 0), ringRow(control, 0));
        assert.deepEqual(ringRow(target, 1), before[3]);
      }
    }
    if (fault) assert.notDeepEqual(generated, ordinary, 'a skipped restore must change the continuation');
    else { assert.deepEqual(generated, ordinary); assert.deepEqual(capture(target), capture(control)); }
  } finally { device.omitRestore = null; target.close(); control.close(); }
}

// Independent allocator check at the pinned checkpoint's real FP32 output widths.
// Kernel allocations are outside this fixture; only the default pool is exercised here.
function checkLogitPoolBuckets() {
  const pool = getBufferPool(device);
  const rowBytes = 200058 * Float32Array.BYTES_PER_ELEMENT;
  const acquire = rows => pool.acquire(rows * rowBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  const four = acquire(4); pool.release(four);
  const one = acquire(1); pool.release(one);
  assert.notEqual(one, four, 'four and one logit rows occupy different pool buckets');
  const next = acquire(1);
  assert.equal(next, one, 'a subsequent one-row allocation reused its own bucket');
  pool.release(next);
}

async function checkLookupAcrossWindow() {
  const target = makeTarget();
  const state = new PipelineState();
  const { kvCache, loopSession, modelConfig } = target._state;
  const prompt = [7, 8, 9, 10, 11, 12, ...Array(1040).fill(3), 7, 8];
  const first = 9;
  const history = [...prompt, first];
  assert.deepEqual(lookupDraft(history.slice(-windowSize), 3, 3, 3), []);
  assert.deepEqual(lookupDraft(history, 3, 3, 3), [10, 11, 12]);
  Object.assign(state, {
    kvCache, loopSession, isLoaded: true, modelConfig: { ...modelConfig, hiddenSize: 1,
      numLayers: 2, stopTokenIds: [2], slidingWindow: windowSize },
    tokenizer: { getSpecialTokens: () => ({ eos: 2 }), getVocabSize: () => vocab },
    runtimeConfig: createDopplerConfig({ runtime: { inference: {
      compute: { activationDtype: 'f32' }, generation: { disableMultiTokenDecode: true },
      session: { decodeLoop: { batchSize: 1, stopCheckMode: 'batch', readbackInterval: 1,
        readbackMode: 'sequential', ringTokens: 1, ringStop: 1, ringStaging: 1, disableCommandBatching: true } },
    } } }).runtime,
  });
  state.executionPlanState = compileExecutionPlanState({ runtimeConfig: state.runtimeConfig, resolvedKernelPath: null, kernelPathSource: 'none' });
  const generator = new PipelineGenerator(state);
  const proposals = [];
  try {
    // The public generator owns input-ID resolution, the transcript, lookup and verification.
    // Supply deterministic model computations and use each real KV slot for the prompt write.
    generator._prefillInputIdsToLogits = async ids => {
      assert.deepEqual(ids, prompt);
      kvCache.clear();
      loopSession.reset();
      const source = device.createBuffer({ size: ids.length * 4 });
      new Uint32Array(source.bytes.buffer).set(ids);
      for (let slot = 0; slot < kvCache.numLayers; slot++) kvCache.updateFromGPU(slot, source, source, 0, ids.length);
      loopSession.slotSeqLens.fill(ids.length);
      state.currentSeqLen = ids.length;
      const ringRows = new Uint32Array(kvCache.getKeyCache(0).bytes.buffer);
      assert.equal(ringRows.length, windowSize);
      assert(!ringRows.includes(10), 'the only candidate suffix has been evicted from the KV ring');
      assert.equal(ringRows[0], 3, 'the prompt has overwritten physical row zero');
      const logits = new Float32Array(vocab); logits[first] = 10;
      return logits;
    };
    generator._prefill = async (ids, options) => {
      assert.equal(options._returnAllLogits, true);
      proposals.push([...ids]);
      const logits = new Float32Array(ids.length * vocab);
      for (const [i, next] of [10, 11, 12, 2].entries()) logits[i * vocab + next] = 10;
      state.currentSeqLen += ids.length;
      return logits;
    };
    generator._decodeNextTokenViaLogits = async () => assert.fail('history lookup missed the only proposal');
    const result = await generator.generateTokenIds('', { inputIds: prompt, useChatTemplate: false,
      maxTokens: 5, temperature: 0, repetitionPenalty: 1, speculation: {
        mode: 'lookup', tokens: 3, minMatchTokens: 3, maxMatchTokens: 3, maxRejectedBlocks: 1,
      } });
    assert.deepEqual(result.inputTokenIds, prompt);
    assert.deepEqual(proposals, [[first, 10, 11, 12]]);
    assert.deepEqual(result.tokenIds, [first, 10, 11, 12, 2]);
    assert.equal(result.stats.speculationAttempts, 3);
    assert.equal(result.stats.speculationAccepted, 3);
  } finally { target.close(); }
}

async function checkError(failure) {
  const control = makeTarget(), target = makeTarget();
  const abort = new AbortController();
  try {
    const first = await ordinaryStep(control, context.at(-1));
    const proposal = [(first + 1) % vocab, 1, 2, 3];
    const before = capture(target);
    target.afterWrite = calls => {
      if (failure === 'abort' && calls === 1) abort.abort();
      if (failure === 'replay' && calls === 2) throw new Error('injected replay failure');
    };
    await assert.rejects(verifySpeculativeTokens(target, context, proposal, opts, abort.signal, () => false),
      failure === 'abort' ? { name: 'AbortError' } : /injected replay failure/);
    assert.deepEqual(capture(target), before);
    assert.equal(target._state.kvCache._journalWindow, null);
    target.afterWrite = null;
    assert.equal(await ordinaryStep(target, context.at(-1)), first);
  } finally { target.close(); control.close(); }
}

setDevice(device, { platformConfig: null });
try {
  for (const mode of ['delta', 'full']) {
    for (const [count, rejected] of [[1, 0], [2, 1], [4, 0], [4, 2]]) await checkRejection(count, rejected, mode);
  }
  for (const accepted of [0, 1, 2]) await checkFourInputs(accepted);
  // Each negative control gets an independent target and checkpoint. On the two-row commit,
  // stale row 1 must stay observable until the following ordinary step overwrites it.
  for (const row of [0, 1]) for (const field of ['keysGPU', 'valuesGPU']) await checkFourInputs(1, { row, field });
  for (const kind of LOOP_CONV_BUFFER_KINDS) await checkFourInputs(1, { kind });
  checkLogitPoolBuckets();
  await checkLookupAcrossWindow();
  await checkError('abort');
  await checkError('replay');
} finally {
  destroyBufferPool(device);
  setDevice(null);
  globalThis.GPUBufferUsage = savedUsage;
}
console.log('fixed-loop speculative recovery: 11 rejections, 8 independent restore omissions, buffer reuse, pre-window lookup and 2 failure paths passed');
