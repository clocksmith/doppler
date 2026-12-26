import { roundLoadTimingMs } from '../../../../loader/load-timing.js';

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
    details: { tokenizer: null, warmGeneration: null },
    totalMs: null,
  };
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
