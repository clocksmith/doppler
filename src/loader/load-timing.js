export function nowMs() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

/** @type {typeof import('./load-timing.js').roundLoadTimingMs} */
export function roundLoadTimingMs(value) {
  return Number.isFinite(value) ? Number(value.toFixed(3)) : null;
}

/** @type {typeof import('./load-timing.js').createLoadTiming} */
export function createLoadTiming(modelId, hasCustomLoader) {
  return {
    schemaVersion: 1,
    source: 'doppler-loader',
    modelId: typeof modelId === 'string' ? modelId : null,
    status: 'running',
    customShardLoader: hasCustomLoader === true,
    byteAccountingMode: hasCustomLoader === true
      ? 'custom-loader-read-progress'
      : 'full-shard-progress',
    totalBytes: null,
    totalShards: null,
    bytesLoaded: 0,
    shardsLoaded: 0,
    bytesPerSecond: null,
    phasesMs: {
      preflight: null,
      tensorLocations: null,
      embeddings: null,
      layers: null,
      finalWeights: null,
      expertPreparation: null,
      cleanup: null,
    },
    expertPreparation: null,
    layers: {
      count: null,
      totalMs: null,
      meanMs: null,
      maxMs: null,
      maxLayer: null,
    },
    totalMs: null,
    failedPhase: null,
    error: null,
  };
}

/** @type {typeof import('./load-timing.js').finishLoadPhase} */
export function finishLoadPhase(loadTiming, phase, startMs) {
  if (!loadTiming?.phasesMs || !phase) return;
  loadTiming.phasesMs[phase] = roundLoadTimingMs(nowMs() - startMs);
}

/** @type {typeof import('./load-timing.js').finishLoadTiming} */
export function finishLoadTiming(loadTiming, status, startMs, error = null, failedPhase = null) {
  if (!loadTiming) return;
  const totalMs = nowMs() - startMs;
  loadTiming.status = status;
  loadTiming.totalMs = roundLoadTimingMs(totalMs);
  loadTiming.bytesPerSecond = totalMs > 0 && Number.isFinite(loadTiming.bytesLoaded)
    ? Math.round((loadTiming.bytesLoaded / totalMs) * 1000)
    : null;
  if (status === 'failed') {
    loadTiming.failedPhase = failedPhase;
    loadTiming.error = /** @type {{ message?: string } | null | undefined} */ (error)?.message ?? String(error ?? 'unknown load error');
  }
}
