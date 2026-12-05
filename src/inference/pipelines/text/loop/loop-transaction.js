import { getDevice } from '../../../../gpu/device.js';
import { getActiveBindGroupCache, setActiveBindGroupCache } from '../../../../gpu/device-bindings.js';
import { getBufferPool } from '../../../../memory/buffer-pool.js';
import { MixedGeometryKVCache } from '../../../kv-cache/mixed-geometry.js';
import {
  captureRowJournal,
  endRowJournal,
  recordRowJournalRestore,
  restoreRowJournalMetadata,
} from '../../../kv-cache/mixed-row-journal.js';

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

/** @param {import('../state.js').PipelineState} state */
function loopDecodeBindGroupReuseEnabled(state) {
  const configured = state.runtimeConfig?.inference?.session?.decodeLoop?.bindGroupReuse;
  if (typeof configured === 'boolean') return configured;
  const env = typeof process !== 'undefined' ? process?.env?.DOPPLER_LOOP_BIND_GROUP_REUSE : null;
  return env === '1' || env === 'true';
}

// A fixed-loop decode step records the same dispatches every token. The step takes its
// temporary buffers in the order the previous step did, so each operation sees the same buffers
// again and its bind group is taken from the session's cache instead of being created.
/** @template T @type {typeof import('./loop-transaction.js').withLoopDecodeBindGroupReuse<T>} */
export async function withLoopDecodeBindGroupReuse(state, action) {
  const device = getDevice();
  if (!isFixedLoopPipelineState(state) || !device || !state.loopSession || !loopDecodeBindGroupReuseEnabled(state)) {
    return action();
  }
  const session = state.loopSession;
  const cache = session.getDecodeBindGroupCache();
  const previous = getActiveBindGroupCache(device);
  const before = cache.getStats();
  const pool = getBufferPool(device);
  const ordered = pool.beginOrderedReuse(session.takeDecodeBufferReserve());
  setActiveBindGroupCache(device, cache);
  try {
    return await action();
  } finally {
    setActiveBindGroupCache(device, previous);
    if (ordered) {
      const held = pool.endOrderedReuse();
      if (session.destroyed) pool.releaseOrderedReuse(held);
      else session.setDecodeBufferReserve(held);
    }
    if (state.stats) {
      const after = cache.getStats();
      state.stats.loopBindGroupHits = (state.stats.loopBindGroupHits ?? 0) + (after.hits - before.hits);
      state.stats.loopBindGroupMisses = (state.stats.loopBindGroupMisses ?? 0) + (after.misses - before.misses);
    }
  }
}

/** @type {typeof import('./loop-transaction.js').resolveLoopRollbackMode} */
export function resolveLoopRollbackMode(state, opts) {
  const requested = opts?._loopRollbackMode;
  if (requested === 'full' || requested === 'delta') return requested;
  const configured = state?.runtimeConfig?.inference?.session?.decodeLoop?.rollback;
  if (configured === 'full' || configured === 'delta') return configured;
  const env = typeof process !== 'undefined' ? process?.env?.DOPPLER_LOOP_ROLLBACK : null;
  return env === 'delta' ? 'delta' : 'full';
}

/**
 * @param {import('../state.js').PipelineState} state
 * @param {number} startTime
 * @param {'full' | 'delta'} mode
 * @param {number} bytes
 */
function recordCapture(state, startTime, mode, bytes) {
  if (!state.stats) return;
  state.stats.loopSnapshotMs = (state.stats.loopSnapshotMs ?? 0) + (performance.now() - startTime);
  state.stats.loopSnapshotCount = (state.stats.loopSnapshotCount ?? 0) + 1;
  state.stats.loopSnapshotBytes = (state.stats.loopSnapshotBytes ?? 0) + bytes;
  state.stats.loopRollbackMode = mode;
}

/** @template T @type {typeof import('./loop-transaction.js').withLoopSequenceTransaction<T>} */
export async function withLoopSequenceTransaction(state, opts, action, plan) {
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
  const plannedTokens = plan?.tokens;
  const mode = resolveLoopRollbackMode(state, safeOpts);
  if (mode === 'delta' && !(Number.isInteger(plannedTokens) && (plannedTokens ?? 0) > 0)) {
    throw new Error('[LoopSession] Delta rollback needs the transaction\'s token count; this call site does not declare one.');
  }
  const token = {};
  activeTransactions.set(state, token);
  const scopedOpts = { ...safeOpts, [LOOP_TRANSACTION]: token };

  const savedSeqLen = state.currentSeqLen;
  const savedDecodeSteps = state.decodeStepCount;
  const kvCache = /** @type {MixedGeometryKVCache} */ (state.kvCache);
  const loopSession = /** @type {import('./loop-session.js').LoopSlotSession} */ (state.loopSession);

  let kvSnapshot = null;
  let convSnapshot = null;
  /** @type {import('../../../kv-cache/mixed-row-journal.js').MixedKVRowJournal | null} */
  let journal = null;
  /** @type {import('./loop-session.js').LoopConvShadow | null} */
  let shadow = null;
  let began = false;

  try {
    const snapshotStart = performance.now();
    if (mode === 'delta') {
      const encoder = device.createCommandEncoder({ label: 'loop_row_journal' });
      journal = captureRowJournal(kvCache, encoder, savedSeqLen, /** @type {number} */ (plannedTokens));
      shadow = loopSession.captureShadow(encoder);
      device.queue.submit([encoder.finish()]);
      recordCapture(state, snapshotStart, mode, journal.bytes + shadow.bytes);
    } else {
      kvSnapshot = await kvCache.captureRingSnapshot();
      convSnapshot = await loopSession.snapshot();
      recordCapture(state, snapshotStart, mode,
        kvSnapshot.ringEntries.reduce((sum, entry) => sum + entry.capacityBytes * 2, 0)
        + Object.values(convSnapshot.buffers ?? {}).reduce((sum, buffer) => sum + buffer.size, 0));
    }
    safeOpts.signal?.throwIfAborted?.();
    began = true;
    const result = await action(scopedOpts);
    safeOpts.signal?.throwIfAborted?.();
    return result;
  } catch (error) {
    const deltaCaptured = mode === 'delta' && journal !== null && shadow !== null;
    if (!began || !(deltaCaptured || (kvSnapshot && convSnapshot))) {
      throw error;
    }
    try {
      await device.queue.onSubmittedWorkDone();
      if (safeOpts._simulateLoopRollbackFailure === true) {
        throw new Error('Simulated loop rollback failure after ring write.');
      }
      if (journal && shadow) {
        const restoreStart = performance.now();
        const encoder = device.createCommandEncoder({ label: 'loop_row_journal_restore' });
        recordRowJournalRestore(kvCache, encoder, journal);
        loopSession.recordShadowRestore(encoder, shadow);
        device.queue.submit([encoder.finish()]);
        await device.queue.onSubmittedWorkDone();
        restoreRowJournalMetadata(kvCache, journal);
        loopSession.restoreShadowMetadata(shadow);
        if (state.stats) {
          state.stats.loopRollbackRestoreMs = (state.stats.loopRollbackRestoreMs ?? 0) + (performance.now() - restoreStart);
        }
      } else if (kvSnapshot && convSnapshot) {
        await kvCache.restoreRingSnapshot(kvSnapshot);
        await loopSession.restore(convSnapshot);
      }
      state.currentSeqLen = savedSeqLen;
      state.decodeStepCount = savedDecodeSteps;
      if (state.stats) {
        state.stats.loopRollbackCount = (state.stats.loopRollbackCount ?? 0) + 1;
      }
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
    if (mode === 'delta') {
      try { endRowJournal(kvCache); } catch { /* preserve transaction cleanup */ }
    }
    if (kvSnapshot) {
      try { kvCache.releaseRingSnapshot(kvSnapshot); } catch { /* ensure convSnapshot and activeTransactions clear */ }
    }
    if (convSnapshot) {
      try { loopSession.releaseSnapshot(convSnapshot); } catch { /* preserve transaction cleanup */ }
    }
    activeTransactions.delete(state);
  }
}
