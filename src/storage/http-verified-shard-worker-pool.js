// Bounded module Web Worker pool for HTTP RDRR shard fetch + SHA-256 verification.
// Lazily spawns up to maxWorkers workers, transfers verified ArrayBuffers zero-copy,
// preserves exact HTTP transport telemetry, distinguishes startup/CSP unavailability
// from data verification failures, and terminates workers cleanly on release/close.

export const WORKER_POOL_UNAVAILABLE_CODE = 'HTTP_VERIFIED_SHARD_WORKER_UNAVAILABLE';
export const WORKER_POOL_CANCELED_CODE = 'HTTP_VERIFIED_SHARD_WORKER_CANCELED';

/** @param {number} [override] */
export function resolveHttpVerifiedShardWorkerCount(override) {
  if (override !== undefined) {
    if (!Number.isSafeInteger(override) || override < 1) {
      throw new Error('HTTP verified shard worker pool maxWorkers must be a positive safe integer.');
    }
    return override;
  }
  const concurrency = Number(globalThis.navigator?.hardwareConcurrency);
  const cores = Number.isFinite(concurrency) && concurrency > 0 ? concurrency : 4;
  return Math.min(6, Math.max(2, Math.floor(cores / 2)));
}

export function isHttpVerifiedShardWorkerPoolSupported() {
  return typeof Worker === 'function';
}

/** Resolve a shard URL on the caller thread against document/location baseURI so
 * relative model roots never resolve against the worker module URL.
 * @param {string} root @param {string} filename */
export function resolveHttpShardUrl(root, filename) {
  const raw = `${root}/${filename}`;
  const base = globalThis.document?.baseURI || globalThis.location?.href;
  if (typeof base === 'string' && base.length > 0) {
    try { return new URL(raw, base).href; } catch { return raw; }
  }
  return raw;
}

/** @type {typeof import('./http-verified-shard-worker-pool.js').createHttpVerifiedShardWorkerBridge} */
export function createHttpVerifiedShardWorkerBridge({
  root,
  enabled,
  httpHooks = null,
  maxWorkers,
  spawn,
}) {
  if (!enabled || (typeof spawn !== 'function' && !isHttpVerifiedShardWorkerPoolSupported())) {
    return { readVerifiedSourceWorker: null, onMarkDemanded: null, onReleaseRetained: null, close: null };
  }
  const pool = createHttpVerifiedShardWorkerPool({ httpHooks, maxWorkers, spawn });
  return {
    readVerifiedSourceWorker: (descriptor, expectedHash, origin) => {
      if (!pool.isAvailable() || descriptor.hashAlgorithm !== 'sha256') return null;
      const filename = String(descriptor.path ?? '').trim().replace(/\\/g, '/').replace(/^\/+/, '');
      if (!filename) return null;
      return pool.fetchAndVerify({
        url: resolveHttpShardUrl(root, filename),
        path: descriptor.path,
        offset: 0,
        length: descriptor.size,
        expectedHash,
        origin,
      });
    },
    onMarkDemanded: (path) => pool.markDemanded(path),
    onReleaseRetained: () => pool.drainForRelease(),
    close: async () => { pool.close(); },
  };
}

/** @param {string} message */
function createUnavailableError(message) {
  return Object.assign(new Error(message), { code: WORKER_POOL_UNAVAILABLE_CODE });
}

/** @param {string} message */
function createCanceledError(message) {
  return Object.assign(new Error(message), { code: WORKER_POOL_CANCELED_CODE });
}

/** @param {string} message @param {string} url @param {number} offset @param {number} length @param {string} [name] */
function createFetchFailureError(message, url, offset, length, name = 'Error') {
  const wrapped = new Error(`HTTP artifact fetch failed for ${url} offset=${offset} length=${length}: ${message}`);
  wrapped.name = name;
  return Object.assign(wrapped, {
    details: { artifactUrl: url, offset, length },
  });
}

/** @type {typeof import('./http-verified-shard-worker-pool.js').createHttpVerifiedShardWorkerPool} */
export function createHttpVerifiedShardWorkerPool(options = {}) {
  const spawn = typeof options.spawn === 'function'
    ? options.spawn
    : () => new Worker(new URL('./http-verified-shard.worker.js', import.meta.url), { type: 'module' });
  const maxWorkers = resolveHttpVerifiedShardWorkerCount(options.maxWorkers);
  const httpHooks = options.httpHooks ?? null;
  httpHooks?.onWorkerPoolInit?.(maxWorkers);

  /** @typedef {{
   *   id: number;
   *   url: string;
   *   path: string;
   *   offset: number;
   *   length: number;
   *   expectedHash: string;
   *   origin: 'prefetch' | 'demand';
   *   httpStarted: boolean;
   *   resolve: (buffer: ArrayBuffer) => void;
   *   reject: (error: Error) => void;
   * }} PendingTask */
  /** @typedef {{
   *   worker: Worker;
   *   busy: boolean;
   *   ready: boolean;
   *   currentTask: PendingTask | null;
   * }} WorkerSlot */

  /** @type {WorkerSlot[]} */
  const workers = [];
  /** @type {PendingTask[]} */
  const queue = [];
  let nextId = 1;
  let closed = false;
  let releasing = false;
  let unavailable = false;
  let spawnCapped = false;
  let hasCompletedAnyTask = false;
  let totalSpawned = 0;
  let totalTerminated = 0;

  /** @param {WorkerSlot} slot */
  function terminateSlot(slot) {
    const idx = workers.indexOf(slot);
    if (idx >= 0) workers.splice(idx, 1);
    slot.busy = false;
    slot.currentTask = null;
    try {
      slot.worker.onmessage = null;
      slot.worker.onerror = null;
      slot.worker.onmessageerror = null;
      slot.worker.terminate();
    } catch {
      // Best-effort cleanup on already-terminated workers.
    }
    totalTerminated += 1;
  }

  /** @param {Error} reason */
  function rejectQueued(reason) {
    const pending = queue.splice(0);
    for (const task of pending) task.reject(reason);
  }

  /** @param {WorkerSlot} slot @param {string} message @param {boolean} allowStartupFallback */
  function handleWorkerFailure(slot, message, allowStartupFallback) {
    const task = slot.currentTask;
    const wasStartup = allowStartupFallback && !slot.ready && !hasCompletedAnyTask;
    terminateSlot(slot);
    if (wasStartup) {
      unavailable = true;
      const reason = createUnavailableError(message);
      if (task) {
        if (task.httpStarted) httpHooks?.onError();
        task.reject(reason);
      }
      for (const sibling of [...workers]) {
        const siblingTask = sibling.currentTask;
        terminateSlot(sibling);
        if (siblingTask) {
          if (siblingTask.httpStarted) httpHooks?.onError();
          siblingTask.reject(reason);
        }
      }
      rejectQueued(reason);
      return;
    }
    if (task) {
      if (task.httpStarted) httpHooks?.onError();
      task.reject(createFetchFailureError(message, task.url, task.offset, task.length));
    }
    if (workers.length === 0 && spawnCapped) {
      unavailable = true;
      rejectQueued(createUnavailableError('HTTP verified shard worker pool lost all worker capacity.'));
      return;
    }
    if (!releasing && !closed) pump();
  }

  /** @returns {WorkerSlot | null} */
  function spawnSlot() {
    if (closed || releasing || unavailable || spawnCapped || workers.length >= maxWorkers) return null;
    /** @type {Worker} */
    let worker;
    try {
      worker = spawn();
    } catch (error) {
      const msg = error instanceof Error ? error.message : String(error);
      if (workers.length === 0) {
        unavailable = true;
        rejectQueued(createUnavailableError(`HTTP verified shard worker unavailable: ${msg}`));
      } else {
        spawnCapped = true;
      }
      return null;
    }
    totalSpawned += 1;
    /** @type {WorkerSlot} */
    const slot = { worker, busy: false, ready: false, currentTask: null };
    worker.onmessage = (event) => {
      const data = event?.data;
      const task = slot.currentTask;
      if (!task || !data || typeof data !== 'object' || data.id !== task.id) return;
      if (data.event === 'fetch-start') {
        slot.ready = true;
        if (!task.httpStarted) {
          task.httpStarted = true;
          httpHooks?.onStart(task.length, false);
        }
        return;
      }
      slot.currentTask = null;
      slot.busy = false;
      slot.ready = true;
      hasCompletedAnyTask = true;
      if (!task.httpStarted) {
        task.httpStarted = true;
        httpHooks?.onStart(task.length, false);
      }
      if (data.ok === true) {
        if (!(data.buffer instanceof ArrayBuffer) || data.buffer.byteLength !== task.length) {
          httpHooks?.onComplete(Number(data.status) || 200, true, Number(data.rawByteLength) || 0);
          task.reject(new Error(
            `Artifact shard short read for verification (${task.path}): ` +
            `expected=${task.length}, got=${data.buffer instanceof ArrayBuffer ? data.buffer.byteLength : 0}.`
          ));
        } else {
          const rawLen = Number.isFinite(data.rawByteLength) ? data.rawByteLength : data.buffer.byteLength;
          httpHooks?.onComplete(Number(data.status) || 200, true, rawLen);
          httpHooks?.onWorkerVerified?.(data.buffer.byteLength);
          task.resolve(data.buffer);
        }
      } else {
        const errName = typeof data.error?.name === 'string' ? data.error.name : 'Error';
        const errMessage = typeof data.error?.message === 'string' ? data.error.message : 'Worker shard verification failed.';
        if (data.httpCompleted === true) {
          httpHooks?.onComplete(Number(data.status) || 200, true, Number(data.rawByteLength) || 0);
          const err = new Error(errMessage);
          err.name = errName;
          task.reject(err);
        } else {
          httpHooks?.onError();
          task.reject(createFetchFailureError(errMessage, task.url, task.offset, task.length, errName));
        }
      }
      if (closed || releasing) {
        terminateSlot(slot);
      } else {
        pump();
      }
    };
    worker.onerror = (event) => {
      event?.preventDefault?.();
      const message = typeof event?.message === 'string' && event.message.length > 0
        ? event.message
        : 'HTTP verified shard worker failed to execute.';
      handleWorkerFailure(slot, message, true);
    };
    worker.onmessageerror = () => {
      handleWorkerFailure(slot, 'HTTP verified shard worker message deserialization failed.', false);
    };
    workers.push(slot);
    return slot;
  }

  function pump() {
    while (queue.length > 0 && !closed && !releasing && !unavailable) {
      let slot = workers.find((candidate) => !candidate.busy) ?? null;
      if (!slot) slot = spawnSlot();
      if (!slot) break;
      const task = queue.shift();
      if (!task) break;
      slot.busy = true;
      slot.currentTask = task;
      httpHooks?.onWorkerActive?.(workers.filter((candidate) => candidate.busy).length);
      try {
        slot.worker.postMessage({
          id: task.id,
          url: task.url,
          path: task.path,
          offset: task.offset,
          length: task.length,
          expectedHash: task.expectedHash,
        });
      } catch (error) {
        const msg = error instanceof Error ? error.message : String(error);
        handleWorkerFailure(slot, msg, false);
      }
    }
    // Zero service capacity invariant: never leave queued tasks stranded with zero workers.
    if (queue.length > 0 && workers.length === 0 && !closed && !releasing) {
      unavailable = true;
      rejectQueued(createUnavailableError('HTTP verified shard worker pool lost all worker capacity.'));
    }
  }

  return {
    isAvailable() {
      return !closed && !releasing && !unavailable;
    },
    fetchAndVerify({ url, path, offset = 0, length, expectedHash, origin = 'demand' }) {
      if (closed || releasing) {
        return Promise.reject(new Error('HTTP verified shard worker pool is closed.'));
      }
      if (unavailable) {
        return Promise.reject(createUnavailableError('HTTP verified shard worker pool is unavailable.'));
      }
      return new Promise((resolve, reject) => {
        queue.push({
          id: nextId++,
          url,
          path,
          offset,
          length,
          expectedHash,
          origin,
          httpStarted: false,
          resolve,
          reject,
        });
        pump();
      });
    },
    markDemanded(path) {
      for (const task of queue) {
        if (task.path === path) task.origin = 'demand';
      }
      for (const slot of workers) {
        if (slot.currentTask?.path === path) slot.currentTask.origin = 'demand';
      }
    },
    drainForRelease() {
      if (releasing) return [];
      releasing = true;
      /** @type {string[]} */
      const canceledPaths = [];
      const pending = queue.splice(0);
      const releaseReason = createCanceledError('HTTP verified shard worker pool released.');
      for (const task of pending) {
        canceledPaths.push(task.path);
        task.reject(releaseReason);
      }
      for (const slot of [...workers]) {
        if (!slot.busy) {
          terminateSlot(slot);
        } else if (slot.currentTask && slot.currentTask.origin === 'prefetch') {
          const task = slot.currentTask;
          terminateSlot(slot);
          if (task.httpStarted) httpHooks?.onCancel?.();
          canceledPaths.push(task.path);
          task.reject(createCanceledError('HTTP verified shard prefetch canceled on release.'));
        }
      }
      return canceledPaths;
    },
    close() {
      if (closed) return;
      closed = true;
      releasing = true;
      rejectQueued(createCanceledError('HTTP verified shard worker pool closed.'));
      for (const slot of [...workers]) {
        const task = slot.currentTask;
        terminateSlot(slot);
        if (task) {
          if (task.httpStarted) httpHooks?.onCancel?.();
          task.reject(createCanceledError('HTTP verified shard worker pool closed.'));
        }
      }
    },
    getStats() {
      return {
        maxWorkers,
        activeWorkers: workers.length,
        busyWorkers: workers.filter((slot) => slot.busy).length,
        queuedTasks: queue.length,
        totalSpawned,
        totalTerminated,
        unavailable,
        releasing,
        closed,
      };
    },
  };
}
