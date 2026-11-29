import { getDevice } from '../../../../gpu/device.js';
import { MixedGeometryKVCache } from '../../../kv-cache/mixed-geometry.js';

const LOOP_TRANSACTION = Symbol('loop-sequence-transaction');
/** @type {WeakMap<object, object>} */
const activeTransactions = new WeakMap();

/** @type {typeof import('./loop-transaction.js').isFixedLoopPipelineState} */
export function isFixedLoopPipelineState(state) {
  return state?.modelConfig?.executionSchedule?.kind === 'fixed-loop';
}

/** @type {typeof import('./loop-transaction.js').assertLoopSessionUsable} */
export function assertLoopSessionUsable(state) {
  if (!isFixedLoopPipelineState(state)) return;
  if (state.loopSequenceCorrupted === true) {
    throw new Error(
      '[LoopSession] Refusing reuse of corrupted loop session after a failed ring/conv update. ' +
      'Reset or reload the model before continuing.'
    );
  }
  if (!state.loopSession || state.loopSession.destroyed) {
    throw new Error('[LoopSession] Loop slot conv-history session is not initialized.');
  }
  if (!(state.kvCache instanceof MixedGeometryKVCache)) {
    throw new Error('[LoopSession] Fixed-loop execution requires MixedGeometryKVCache.');
  }
}

/** @template T @type {typeof import('./loop-transaction.js').withLoopSequenceTransaction<T>} */
export async function withLoopSequenceTransaction(state, opts, action) {
  if (!isFixedLoopPipelineState(state)) {
    return action(opts ?? {});
  }
  assertLoopSessionUsable(state);

  /** @type {import('./loop-transaction.js').LoopTransactionOptions & Record<symbol, unknown>} */
  const safeOpts = /** @type {import('./loop-transaction.js').LoopTransactionOptions & Record<symbol, unknown>} */ (opts ?? {});
  const existing = activeTransactions.get(state);
  if (existing && safeOpts[LOOP_TRANSACTION] === existing) {
    return action(safeOpts);
  }
  if (existing) {
    throw new Error('[LoopSession] Concurrent sequence mutation on a fixed-loop session is not supported.');
  }

  const device = getDevice();
  if (!device) {
    throw new Error('[LoopSession] Fixed-loop sequence transaction requires a live GPU device.');
  }

  safeOpts.signal?.throwIfAborted?.();
  const token = {};
  activeTransactions.set(state, token);
  const scopedOpts = { ...safeOpts, [LOOP_TRANSACTION]: token };

  const savedSeqLen = state.currentSeqLen;
  const savedDecodeSteps = state.decodeStepCount;
  const kvCache = /** @type {MixedGeometryKVCache} */ (state.kvCache);
  const loopSession = /** @type {import('./loop-session.js').LoopSlotSession} */ (state.loopSession);

  let kvSnapshot = null;
  let convSnapshot = null;
  let began = false;

  try {
    kvSnapshot = await kvCache.captureRingSnapshot();
    convSnapshot = await loopSession.snapshot();
    safeOpts.signal?.throwIfAborted?.();
    began = true;
    const result = await action(scopedOpts);
    safeOpts.signal?.throwIfAborted?.();
    return result;
  } catch (error) {
    if (!began || !kvSnapshot || !convSnapshot) {
      throw error;
    }
    try {
      await device.queue.onSubmittedWorkDone();
      if (safeOpts._simulateLoopRollbackFailure === true) {
        throw new Error('Simulated loop rollback failure after ring write.');
      }
      await kvCache.restoreRingSnapshot(kvSnapshot);
      await loopSession.restore(convSnapshot);
      state.currentSeqLen = savedSeqLen;
      state.decodeStepCount = savedDecodeSteps;
    } catch (rollbackError) {
      state.loopSequenceCorrupted = true;
      state.isLoaded = false;
      throw new AggregateError(
        [error, rollbackError],
        '[LoopSession] Rollback after ring/conv write failed; session poisoned and refuses reuse until reset/reload.',
        { cause: error }
      );
    }
    throw error;
  } finally {
    if (kvSnapshot) {
      kvCache.releaseRingSnapshot(kvSnapshot);
    }
    if (convSnapshot) {
      loopSession.releaseSnapshot(convSnapshot);
    }
    activeTransactions.delete(state);
  }
}
