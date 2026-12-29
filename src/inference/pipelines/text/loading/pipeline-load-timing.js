import { roundLoadTimingMs } from '../../../../loader/load-timing.js';

/** @typedef {import('../../../../storage/artifact-storage-context.js').StorageTelemetrySnapshot} StorageTelemetrySnapshot */

/** @type {WeakMap<object, Record<string, StorageTelemetrySnapshot>>} */
const storageCheckpointStore = new WeakMap();

/** @param {object} next @param {object | null} prev */
function diffCounterMap(next, prev) {
  const prevRecord = /** @type {Record<string, number> | null} */ (prev);
  /** @type {Record<string, number>} */
  const out = {};
  for (const [key, value] of Object.entries(next)) {
    const base = prevRecord ? (prevRecord[key] ?? 0) : 0;
    out[key] = Number(value) - base;
  }
  return Object.freeze(out);
}

/** Counter-only delta between two telemetry snapshots; gauges and lifetime peaks are never subtracted.
 * @param {StorageTelemetrySnapshot} next
 * @param {StorageTelemetrySnapshot | null} prev */
function diffStorageSnapshots(next, prev) {
  return Object.freeze({
    logicalIo: diffCounterMap(next.logicalIo.counters, prev?.logicalIo.counters ?? null),
    retained: diffCounterMap(next.retained.counters, prev?.retained.counters ?? null),
    httpTransport: next.httpTransport
      ? diffCounterMap(next.httpTransport.counters, prev?.httpTransport?.counters ?? null)
      : null,
  });
}

/** @param {Record<string, StorageTelemetrySnapshot>} checkpoints @param {'pre-release' | 'post-release'} status */
function buildStorageTelemetryReport(checkpoints, status) {
  const beforeLoad = checkpoints.beforeLoadWeights ?? null;
  const afterLoad = checkpoints.afterLoadWeights ?? null;
  const beforeWarm = checkpoints.beforeWarmGeneration ?? null;
  const afterWarm = checkpoints.afterWarmGeneration ?? null;
  const preRelease = checkpoints.preRelease ?? null;
  const finalSnap = checkpoints.final ?? null;
  const lastPreRelease = preRelease ?? afterWarm ?? beforeWarm ?? afterLoad ?? beforeLoad;
  const residualAnchor = afterWarm ?? afterLoad ?? beforeLoad;
  return Object.freeze({
    schemaVersion: 1,
    status,
    phases: Object.freeze({
      preLoad: beforeLoad ? diffStorageSnapshots(beforeLoad, null) : null,
      loadWeights: beforeLoad && afterLoad ? diffStorageSnapshots(afterLoad, beforeLoad) : null,
      betweenLoadAndWarm: afterLoad && beforeWarm ? diffStorageSnapshots(beforeWarm, afterLoad) : null,
      warmGeneration: beforeWarm && afterWarm ? diffStorageSnapshots(afterWarm, beforeWarm) : null,
      residualPreRelease: preRelease && residualAnchor ? diffStorageSnapshots(preRelease, residualAnchor) : null,
      postRelease: finalSnap ? diffStorageSnapshots(finalSnap, lastPreRelease) : null,
    }),
    preRelease,
    final: finalSnap,
  });
}

/** @type {typeof import('./pipeline-load-timing.js').destroyMoERouter} */
export function destroyMoERouter(router) {
  if (router && typeof router.destroy === 'function') {
    router.destroy();
  }
}

/**
 * @param {{ message: string; name: string; code: undefined; details: unknown; }} error
 * @param {unknown} phase
 */
function createPipelineLoadPhaseError(error, phase, context = {}) {
  const message = error?.message || String(error);
  const wrapped = /** @type {Error & { code?: unknown, details?: unknown }} */ (new Error(
    `Pipeline load phase "${phase}" failed: ${message}`,
    error instanceof Error ? { cause: error } : undefined
  ));
  wrapped.name = error?.name || 'Error';
  if (error?.code !== undefined) {
    wrapped.code = error.code;
  }
  wrapped.details = {
    ...(error?.details && typeof error.details === 'object' ? error.details : {}),
    pipelineLoadPhase: phase,
    ...context,
  };
  return wrapped;
}

/**
 * @template T
 * @param {string} phase
 * @param {{} | undefined} context
 * @param {() => Promise<T> | T} run
 */
async function withPipelineLoadPhase(phase, context, run) {
  try {
    return await run();
  } catch (error) {
    if (error?.details?.pipelineLoadPhase) {
      throw error;
    }
    throw createPipelineLoadPhaseError(error, phase, context);
  }
}

/** @type {typeof import('./pipeline-load-timing.js').createPipelineLoadTiming} */
export function createPipelineLoadTiming(modelId) {
  return {
    schemaVersion: 1,
    source: 'doppler-pipeline',
    modelId: typeof modelId === 'string' ? modelId : null,
    status: 'running',
    phasesMs: {
      reset: null,
      configResolution: null,
      kernelWarmup: null,
      tokenizer: null,
      executionSetup: null,
      loadWeights: null,
      rope: null,
      convStates: null,
      warmGeneration: null,
    },
    details: { tokenizer: null, warmGeneration: null, storage: null },
    totalMs: null,
  };
}

/** @type {typeof import('./pipeline-load-timing.js').recordPipelineStorageCheckpoint} */
export function recordPipelineStorageCheckpoint(loadTiming, storageContext, checkpoint) {
  if (!loadTiming?.details || typeof storageContext?.getStorageTelemetry !== 'function') return;
  let checkpoints = storageCheckpointStore.get(loadTiming);
  if (!checkpoints) {
    checkpoints = {};
    storageCheckpointStore.set(loadTiming, checkpoints);
  }
  checkpoints[checkpoint] = storageContext.getStorageTelemetry();
  loadTiming.details.storage = buildStorageTelemetryReport(
    checkpoints,
    checkpoints.final ? 'post-release' : 'pre-release'
  );
}

/** Sample final post-release totals synchronously after the outer owner calls releaseRetainedSources().
 * @type {typeof import('./pipeline-load-timing.js').finalizePipelineStorageTelemetry} */
export function finalizePipelineStorageTelemetry(loadTiming, storageContext) {
  if (!loadTiming?.details || typeof storageContext?.getStorageTelemetry !== 'function') return;
  let checkpoints = storageCheckpointStore.get(loadTiming);
  if (!checkpoints) {
    checkpoints = {};
    storageCheckpointStore.set(loadTiming, checkpoints);
  }
  checkpoints.final = storageContext.getStorageTelemetry();
  loadTiming.details.storage = buildStorageTelemetryReport(checkpoints, 'post-release');
}

/** @type {typeof import('./pipeline-load-timing.js').finishPipelineLoadTimingPhase} */
export function finishPipelineLoadTimingPhase(loadTiming, phase, startMs) {
  if (!loadTiming?.phasesMs || !phase) return;
  const elapsedMs = roundLoadTimingMs(performance.now() - startMs);
  const currentMs = loadTiming.phasesMs[phase];
  loadTiming.phasesMs[phase] = Number.isFinite(currentMs)
    ? roundLoadTimingMs(currentMs + elapsedMs)
    : elapsedMs;
}

/** @type {typeof import('./pipeline-load-timing.js').timedPipelineLoadPhase} */
export async function timedPipelineLoadPhase(loadTiming, phase, context, run) {
  const startMs = performance.now();
  try {
    return await withPipelineLoadPhase(phase, context, run);
  } finally {
    finishPipelineLoadTimingPhase(loadTiming, phase, startMs);
  }
}
