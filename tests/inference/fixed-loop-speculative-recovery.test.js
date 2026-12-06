import assert from 'node:assert/strict';
import { setDevice } from '../../src/gpu/device.js';
import { MixedGeometryKVCache } from '../../src/inference/kv-cache/mixed-geometry.js';
import { verifySpeculativeTokens } from '../../src/inference/pipelines/text/generator/session/speculative-runtime.js';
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
  features: new Set(), limits: { maxBufferSize: 1 << 20, maxStorageBufferBindingSize: 1 << 20 },
  createBindGroup() { throw new Error('The rollback fixture has no kernels.'); },
  createBuffer({ size }) {
    return { size, bytes: new Uint8Array(size), destroy() {} };
  },
  createCommandEncoder() {
    const commands = [];
    return {
      clearBuffer(buffer, offset, size) {
        commands.push(() => buffer.bytes.fill(0, offset, offset + size));
      },
      copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
        assert.ok(srcOffset + size <= src.size && dstOffset + size <= dst.size);
        commands.push(() => dst.bytes.set(src.bytes.subarray(srcOffset, srcOffset + size), dstOffset));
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
          const next = (token + pos + ring.keysGPU.bytes[0] + ring.valuesGPU.bytes[4]
            + loopSession.getBuffer('kConv').bytes[0]) % vocab;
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
  await checkError('abort');
  await checkError('replay');
} finally {
  setDevice(null);
  globalThis.GPUBufferUsage = savedUsage;
}
console.log('fixed-loop speculative recovery: 8 rejections and 2 failure paths passed');
