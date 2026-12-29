import { normalizePositiveInteger } from '../formats/source-runtime.js';
import { toArrayBuffer, toUint8Array } from '../formats/array-buffer.js';

const PREFLIGHT_CONCURRENCY = 6;
const MAX_TRACKED_INTERVALS = 512;
const DEFAULT_STREAM_CHUNK_BYTES = 16 * 1024 * 1024;
const LOOKAHEAD_DEPTH = 5;
const MAX_PREFETCH_IN_FLIGHT = 6;

/** Shards a text load reads, in order: those holding any tensor that is not vision or audio.
 * Null when the manifest keeps its tensors in another file.
 * @type {import('./artifact-range-loaders.js').listReadAheadShards} */
export function listReadAheadShards(tensors) {
  if (!tensors) return null;
  const indices = new Set();
  for (const tensor of Object.values(tensors)) {
    if (tensor.role === 'vision' || tensor.role === 'audio') continue;
    for (const { shardIndex } of tensor.spans ?? [{ shardIndex: tensor.shard }]) indices.add(shardIndex);
  }
  return [...indices].sort((a, b) => a - b);
}

/** @param {Array<[number, number]>} intervals @param {number} start @param {number} length */
function recordIntervalUnion(intervals, start, length) {
  const end = start + length;
  let overlap = 0;
  for (let i = 0; i < intervals.length; i++) {
    const lo = Math.max(start, intervals[i][0]);
    const hi = Math.min(end, intervals[i][1]);
    if (hi > lo) overlap += hi - lo;
  }
  let mergeStart = start;
  let mergeEnd = end;
  /** @type {Array<[number, number]>} */
  const next = [];
  let inserted = false;
  for (let i = 0; i < intervals.length; i++) {
    const [a, b] = intervals[i];
    if (b < mergeStart) {
      next.push([a, b]);
    } else if (a > mergeEnd) {
      if (!inserted) {
        next.push([mergeStart, mergeEnd]);
        inserted = true;
      }
      next.push([a, b]);
    } else {
      mergeStart = Math.min(mergeStart, a);
      mergeEnd = Math.max(mergeEnd, b);
    }
  }
  if (!inserted) next.push([mergeStart, mergeEnd]);
  return { overlap, next };
}

/** @param {Array<[number, number]> | null} intervals @param {number} size */
function sumIntervalBytes(intervals, size) {
  if (!intervals || intervals.length === 0) return 0;
  let total = 0;
  for (let i = 0; i < intervals.length; i++) {
    total += intervals[i][1] - intervals[i][0];
  }
  return Math.min(size, total);
}

/** Diagnostics-only telemetry collector for RDRR logical I/O, retention, and optional HTTP shard fetches.
 * @type {import('./artifact-range-loaders.js').createStorageTelemetry} */
export function createStorageTelemetry(options = {}) {
  const logicalCounters = {
    preflightReadCount: 0,
    preflightReadBytes: 0,
    loadShardDirectVerifyCount: 0,
    loadShardDirectVerifyBytes: 0,
    retainedVerifyReadCount: 0,
    retainedVerifyReadBytes: 0,
    bufferedVerifyReadCount: 0,
    bufferedVerifyReadBytes: 0,
    streamVerifyCount: 0,
    streamVerifyBytes: 0,
    fallbackRangeReadCount: 0,
    fallbackRangeReadBytes: 0,
    fallbackReadIntoCount: 0,
    fallbackReadIntoBytes: 0,
    fallbackStreamRemainderCount: 0,
    fallbackStreamRemainderBytes: 0,
    failedVerifyCount: 0,
    failedReadCount: 0,
  };
  const logicalGauges = {
    pendingOps: 0,
  };

  const retainedCounters = {
    firstDemandShards: 0,
    firstDemandBytes: 0,
    prefetchIssuedShards: 0,
    prefetchIssuedBytes: 0,
    prefetchDemandedShards: 0,
    prefetchDemandedBytes: 0,
    verifiedRetainedShards: 0,
    verifiedRetainedBytes: 0,
    failedRetainedShards: 0,
    failedRetainedBytes: 0,
    retainedHitCount: 0,
    retainedHitBytes: 0,
    repeatedRangeCount: 0,
    repeatedRangeBytes: 0,
    evictedBeforeDemandShards: 0,
    evictedBeforeDemandBytes: 0,
    evictedPartiallyReadShards: 0,
    evictedPartiallyReadUnreadBytes: 0,
    evictedUnknownCoverageShards: 0,
    evictedInFlightShards: 0,
    evictedInFlightBytes: 0,
    unreadExhaustedDropShards: 0,
    prematureUnreadDropShards: 0,
    prematureUnreadDropUniqueUnreadBytes: 0,
    unreadExhaustedUnknownCoverageShards: 0,
    unusedPrefetchShards: 0,
    unusedPrefetchBytes: 0,
    releasedPartiallyReadShards: 0,
    releasedPartiallyReadUnreadBytes: 0,
    releasedUnknownCoverageShards: 0,
    releasedInFlightShards: 0,
    releasedInFlightBytes: 0,
    retainedMissAfterEvictionCount: 0,
    retainedMissAfterEvictionBytes: 0,
    retainedMissAfterFullReadCount: 0,
    retainedMissAfterFullReadBytes: 0,
    retainedMissAfterPrematureDropCount: 0,
    retainedMissAfterPrematureDropBytes: 0,
    retainedMissAfterUnknownDropCount: 0,
    retainedMissAfterUnknownDropBytes: 0,
    retainedMissAfterReleaseCount: 0,
    retainedMissAfterReleaseBytes: 0,
    unretainedRangeReadCount: 0,
    unretainedRangeReadBytes: 0,
    intervalTrackingTruncations: 0,
  };
  const retainedGauges = {
    reservedBytes: 0,
    reservedShards: 0,
    residentBytes: 0,
    residentShards: 0,
    inFlightCount: 0,
    inFlightBytes: 0,
    peakReservedBytes: 0,
    peakReservedShards: 0,
    peakResidentBytes: 0,
    peakResidentShards: 0,
    pendingUnusedPrefetchShards: 0,
    pendingUnusedPrefetchBytes: 0,
    released: false,
  };

  const httpConfig = options.httpTransport ?? null;
  const httpCounters = httpConfig ? {
    requestsIssued: 0,
    preflightRequestsIssued: 0,
    dataRequestsIssued: 0,
    requestedBytes: 0,
    responsesCompleted: 0,
    rawBodyBytesReceived: 0,
    partial206Responses: 0,
    partial206BodyBytes: 0,
    ignoredRange200Responses: 0,
    ignoredRange200BodyBytes: 0,
    full200Responses: 0,
    full200BodyBytes: 0,
    failedRequests: 0,
    workerVerifiedRequests: 0,
    workerVerifiedBytes: 0,
    workerFallbackRequests: 0,
  } : null;
  const httpGauges = httpConfig ? { pendingRequests: 0, workerLimit: 0, peakWorkerInFlight: 0 } : null;

  /** @type {(() => { pendingUnusedPrefetchShards: number, pendingUnusedPrefetchBytes: number }) | null} */
  let pendingUnusedReader = null;

  return {
    logicalCounters,
    logicalGauges,
    retainedCounters,
    retainedGauges,
    setPendingUnusedReader(reader) {
      pendingUnusedReader = reader;
    },
    httpHooks: httpCounters && httpGauges ? {
      onStart(requestedBytes, isPreflight) {
        httpCounters.requestsIssued += 1;
        if (isPreflight) httpCounters.preflightRequestsIssued += 1;
        else httpCounters.dataRequestsIssued += 1;
        if (Number.isFinite(requestedBytes) && requestedBytes > 0) {
          httpCounters.requestedBytes += requestedBytes;
        }
        httpGauges.pendingRequests += 1;
      },
      onComplete(status, hasRange, rawBodyBytes) {
        httpGauges.pendingRequests = Math.max(0, httpGauges.pendingRequests - 1);
        httpCounters.responsesCompleted += 1;
        httpCounters.rawBodyBytesReceived += rawBodyBytes;
        if (status === 206) {
          httpCounters.partial206Responses += 1;
          httpCounters.partial206BodyBytes += rawBodyBytes;
        } else if (hasRange && status === 200) {
          httpCounters.ignoredRange200Responses += 1;
          httpCounters.ignoredRange200BodyBytes += rawBodyBytes;
        } else {
          httpCounters.full200Responses += 1;
          httpCounters.full200BodyBytes += rawBodyBytes;
        }
      },
      onError() { httpGauges.pendingRequests = Math.max(0, httpGauges.pendingRequests - 1); httpCounters.failedRequests += 1; },
      onCancel() { httpGauges.pendingRequests = Math.max(0, httpGauges.pendingRequests - 1); },
      onWorkerVerified(verifiedBytes) { httpCounters.workerVerifiedRequests += 1; if (Number.isFinite(verifiedBytes) && verifiedBytes > 0) httpCounters.workerVerifiedBytes += verifiedBytes; },
      onWorkerFallback() { httpCounters.workerFallbackRequests += 1; },
      onWorkerPoolInit(limit) { if (Number.isFinite(limit) && limit > 0) httpGauges.workerLimit = Math.floor(limit); },
      onWorkerActive(active) { if (Number.isFinite(active) && active > httpGauges.peakWorkerInFlight) httpGauges.peakWorkerInFlight = Math.floor(active); },
    } : null,
    getSnapshot() {
      const pendingUnused = pendingUnusedReader ? pendingUnusedReader() : {
        pendingUnusedPrefetchShards: 0,
        pendingUnusedPrefetchBytes: 0,
      };
      return Object.freeze({
        schemaVersion: 1,
        logicalIo: Object.freeze({
          counters: Object.freeze({ ...logicalCounters }),
          gauges: Object.freeze({ ...logicalGauges }),
        }),
        retained: Object.freeze({
          counters: Object.freeze({ ...retainedCounters }),
          gauges: Object.freeze({
            ...retainedGauges,
            pendingUnusedPrefetchShards: pendingUnused.pendingUnusedPrefetchShards,
            pendingUnusedPrefetchBytes: pendingUnused.pendingUnusedPrefetchBytes,
          }),
        }),
        httpTransport: httpConfig && httpCounters && httpGauges ? Object.freeze({
          scope: 'shard-fetch-only',
          cacheMode: 'no-store',
          rangeBlockCache: Object.freeze({ ...httpConfig.rangeBlockCache }),
          counters: Object.freeze({ ...httpCounters }),
          gauges: Object.freeze({ ...httpGauges }),
        }) : null,
      });
    },
  };
}

/** Whole verified shards kept in memory up to maxBytes, so the ranges a loader asks for
 * come from the bytes that were checked instead of from a second download.
 * @type {import('./artifact-range-loaders.js').createRetainedSources} */
export function createRetainedSources({
  shardSources,
  readVerifiedSource,
  verifiedSourceTasks,
  maxBytes,
  readAhead = null,
  readAheadEnabled = true,
  telemetry = null,
  onMarkDemanded = null,
  onRelease = null,
}) {
  /** @typedef {{
   *   path: string,
   *   size: number,
   *   origin: 'prefetch' | 'demand',
   *   demanded: boolean,
   *   active: boolean,
   *   settled: boolean,
   *   resident: boolean,
   *   unreadBytes: number,
   *   intervals: Array<[number, number]> | null,
   *   intervalTruncated: boolean,
   *   task: Promise<ArrayBuffer>,
   *   verified?: Promise<void>
   * }} Entry */
  /** @type {Map<string, Entry>} */
  const retained = new Map();
  /** @type {Map<string, Entry>} */
  const unsettledEntries = new Map();
  /** @type {Map<string, 'fifo-evicted' | 'consumed-full' | 'premature-unread-drop' | 'unread-exhausted-unknown' | 'released' | 'failed'>} */
  const priorDropCause = new Map();
  let totalBytes = 0;
  let inFlightShards = 0;
  let droppedInFlightBytes = 0;
  let released = false;
  const rc = telemetry?.retainedCounters ?? null;
  const rg = telemetry?.retainedGauges ?? null;

  telemetry?.setPendingUnusedReader(() => {
    let pendingUnusedPrefetchShards = 0, pendingUnusedPrefetchBytes = 0;
    for (const entry of retained.values()) {
      if (entry.origin === 'prefetch' && !entry.demanded) { pendingUnusedPrefetchShards += 1; pendingUnusedPrefetchBytes += entry.size; }
    }
    return { pendingUnusedPrefetchShards, pendingUnusedPrefetchBytes };
  });

  /** @param {Entry} entry @param {'fifo-evicted' | 'unread-exhausted' | 'released' | 'failed'} cause */
  function drop(entry, cause) {
    if (!entry.active || retained.get(entry.path) !== entry) return;
    entry.active = false; retained.delete(entry.path); totalBytes -= entry.size;
    if (!entry.settled) droppedInFlightBytes += entry.size;
    const coverageKnown = !entry.intervalTruncated;
    const uniqueReadBytes = coverageKnown ? sumIntervalBytes(entry.intervals, entry.size) : 0;
    const uniqueUnreadBytes = coverageKnown ? Math.max(0, entry.size - uniqueReadBytes) : 0;
    entry.intervals = null;
    const recordedCause = cause === 'unread-exhausted'
      ? (!coverageKnown ? 'unread-exhausted-unknown' : uniqueUnreadBytes > 0 ? 'premature-unread-drop' : 'consumed-full')
      : cause;
    priorDropCause.set(entry.path, recordedCause);
    if (rg) {
      rg.reservedBytes = totalBytes;
      rg.reservedShards = retained.size;
      if (entry.resident) {
        entry.resident = false;
        rg.residentBytes = Math.max(0, rg.residentBytes - entry.size);
        rg.residentShards = Math.max(0, rg.residentShards - 1);
      }
    } else if (entry.resident) {
      entry.resident = false;
    }
    if (!rc) return;
    if (cause === 'fifo-evicted') {
      if (!entry.settled) {
        rc.evictedInFlightShards += 1;
        rc.evictedInFlightBytes += entry.size;
      }
      if (!entry.demanded) {
        rc.evictedBeforeDemandShards += 1;
        rc.evictedBeforeDemandBytes += entry.size;
      } else if (!coverageKnown) {
        rc.evictedUnknownCoverageShards += 1;
      } else if (uniqueUnreadBytes > 0) {
        rc.evictedPartiallyReadShards += 1;
        rc.evictedPartiallyReadUnreadBytes += uniqueUnreadBytes;
      }
    } else if (cause === 'unread-exhausted') {
      rc.unreadExhaustedDropShards += 1;
      if (!coverageKnown) {
        rc.unreadExhaustedUnknownCoverageShards += 1;
      } else if (uniqueUnreadBytes > 0) {
        rc.prematureUnreadDropShards += 1;
        rc.prematureUnreadDropUniqueUnreadBytes += uniqueUnreadBytes;
      }
    } else if (cause === 'released') {
      if (!entry.settled) {
        rc.releasedInFlightShards += 1;
        rc.releasedInFlightBytes += entry.size;
      }
      if (entry.origin === 'prefetch' && !entry.demanded) {
        rc.unusedPrefetchShards += 1;
        rc.unusedPrefetchBytes += entry.size;
      } else if (!coverageKnown) {
        rc.releasedUnknownCoverageShards += 1;
      } else if (uniqueUnreadBytes > 0) {
        rc.releasedPartiallyReadShards += 1;
        rc.releasedPartiallyReadUnreadBytes += uniqueUnreadBytes;
      }
    }
  }

  /** @param {number} index @param {'prefetch' | 'demand'} origin */
  function retain(index, origin) {
    const descriptor = shardSources[index];
    if (!descriptor || descriptor.size <= 0 || descriptor.size > maxBytes / 2) return null;
    const existing = retained.get(descriptor.path);
    if (existing) {
      if (origin === 'demand' && !existing.demanded) {
        existing.demanded = true;
        onMarkDemanded?.(descriptor.path);
        if (rc && existing.origin === 'prefetch') {
          rc.prefetchDemandedShards += 1;
          rc.prefetchDemandedBytes += existing.size;
        }
      }
      return existing;
    }
    // Verified earlier and already released: a later range reads only what it needs.
    if (verifiedSourceTasks.has(descriptor.path)) return null;
    if (origin === 'prefetch') {
      if (totalBytes + droppedInFlightBytes + descriptor.size > maxBytes || inFlightShards >= MAX_PREFETCH_IN_FLIGHT) return null;
    } else {
      for (const entry of retained.values()) { if (totalBytes + descriptor.size <= maxBytes) break; drop(entry, 'fifo-evicted'); }
    }
    priorDropCause.delete(descriptor.path);
    const task = readVerifiedSource(descriptor, origin);
    /** @type {Entry} */
    const entry = {
      path: descriptor.path, size: descriptor.size, origin, demanded: origin === 'demand', active: true,
      settled: false, resident: false, unreadBytes: descriptor.size, intervals: rc ? [] : null, intervalTruncated: false, task,
    };
    retained.set(descriptor.path, entry);
    unsettledEntries.set(descriptor.path, entry);
    totalBytes += descriptor.size;
    inFlightShards += 1;
    if (rc && rg) {
      if (origin === 'demand') { rc.firstDemandShards += 1; rc.firstDemandBytes += descriptor.size; }
      else { rc.prefetchIssuedShards += 1; rc.prefetchIssuedBytes += descriptor.size; }
      rg.reservedBytes = totalBytes; rg.reservedShards = retained.size;
      rg.inFlightCount += 1; rg.inFlightBytes += descriptor.size;
      if (rg.reservedBytes > rg.peakReservedBytes) rg.peakReservedBytes = rg.reservedBytes;
      if (rg.reservedShards > rg.peakReservedShards) rg.peakReservedShards = rg.reservedShards;
    }
    const settleFlight = () => {
      entry.settled = true;
      if (unsettledEntries.get(entry.path) === entry) unsettledEntries.delete(entry.path);
      inFlightShards = Math.max(0, inFlightShards - 1);
      if (!entry.active) droppedInFlightBytes = Math.max(0, droppedInFlightBytes - entry.size);
    };
    const verified = task.then(() => {
      if (entry.settled) return;
      settleFlight();
      if (rc && rg) {
        rg.inFlightCount = Math.max(0, rg.inFlightCount - 1); rg.inFlightBytes = Math.max(0, rg.inFlightBytes - entry.size);
        rc.verifiedRetainedShards += 1; rc.verifiedRetainedBytes += entry.size;
        if (entry.active) {
          entry.resident = true; rg.residentBytes += entry.size; rg.residentShards += 1;
          if (rg.residentBytes > rg.peakResidentBytes) rg.peakResidentBytes = rg.residentBytes;
          if (rg.residentShards > rg.peakResidentShards) rg.peakResidentShards = rg.residentShards;
        }
      }
    });
    entry.verified = verified;
    verifiedSourceTasks.set(descriptor.path, verified);
    verified.catch((error) => {
      if (!entry.settled) {
        settleFlight();
        if (rc && rg) {
          rg.inFlightCount = Math.max(0, rg.inFlightCount - 1); rg.inFlightBytes = Math.max(0, rg.inFlightBytes - entry.size);
          if (error?.code !== 'HTTP_VERIFIED_SHARD_WORKER_CANCELED') { rc.failedRetainedShards += 1; rc.failedRetainedBytes += entry.size; }
        }
      }
      if (entry.active) drop(entry, 'failed'); else if (!retained.has(entry.path)) priorDropCause.set(entry.path, 'failed');
      if (verifiedSourceTasks.get(descriptor.path) === verified) verifiedSourceTasks.delete(descriptor.path);
    });
    return entry;
  }

  /** @param {number} index */
  function scheduleLookahead(index) {
    if (!readAheadEnabled || maxBytes <= 0 || released) return;
    const total = readAhead ? readAhead.length : shardSources.length;
    let slots = 0;
    for (let i = readAhead ? 0 : index + 1; i < total && slots < LOOKAHEAD_DEPTH; i += 1) {
      const candidate = readAhead ? readAhead[i] : i;
      if (candidate <= index) continue;
      const desc = shardSources[candidate];
      if (!desc || desc.size <= 0 || desc.size > maxBytes / 2) continue;
      slots += 1;
      if (retained.has(desc.path) || verifiedSourceTasks.has(desc.path)) continue;
      if (totalBytes + droppedInFlightBytes + desc.size > maxBytes || inFlightShards >= MAX_PREFETCH_IN_FLIGHT) break;
      retain(candidate, 'prefetch');
    }
  }

  /** @param {number} index @param {number} length */
  function recordMiss(index, length) {
    if (!rc) return;
    const descriptor = shardSources[index];
    const cause = descriptor ? priorDropCause.get(descriptor.path) : undefined;
    if (cause === 'fifo-evicted') { rc.retainedMissAfterEvictionCount += 1; rc.retainedMissAfterEvictionBytes += length; }
    else if (cause === 'consumed-full') { rc.retainedMissAfterFullReadCount += 1; rc.retainedMissAfterFullReadBytes += length; }
    else if (cause === 'premature-unread-drop') { rc.retainedMissAfterPrematureDropCount += 1; rc.retainedMissAfterPrematureDropBytes += length; }
    else if (cause === 'unread-exhausted-unknown') { rc.retainedMissAfterUnknownDropCount += 1; rc.retainedMissAfterUnknownDropBytes += length; }
    else if (cause === 'released') { rc.retainedMissAfterReleaseCount += 1; rc.retainedMissAfterReleaseBytes += length; }
    else { rc.unretainedRangeReadCount += 1; rc.unretainedRangeReadBytes += length; }
  }

  /** @param {number} index @param {number} start @param {number} length @param {number} missBytes @param {boolean} copy */
  async function readRetainedSlice(index, start, length, missBytes, copy) {
    const entry = maxBytes > 0 && !released ? retain(index, 'demand') : null;
    if (!entry) {
      recordMiss(index, missBytes);
      return null;
    }
    // Prefetch upcoming shards without evicting active retained shards when read-ahead is enabled.
    scheduleLookahead(index);
    const source = await entry.task;
    if (rc) {
      rc.retainedHitCount += 1;
      rc.retainedHitBytes += length;
      if (entry.intervals && !entry.intervalTruncated && length > 0) {
        const { overlap, next } = recordIntervalUnion(entry.intervals, start, length);
        if (overlap > 0) {
          rc.repeatedRangeCount += 1;
          rc.repeatedRangeBytes += overlap;
        }
        if (next.length > MAX_TRACKED_INTERVALS) {
          entry.intervalTruncated = true;
          entry.intervals = null;
          rc.intervalTrackingTruncations += 1;
        } else {
          entry.intervals = next;
        }
      }
    }
    entry.unreadBytes -= length;
    if (entry.unreadBytes <= 0) drop(entry, 'unread-exhausted');
    if (copy) return source.slice(start, start + length);
    const clampedStart = Math.max(0, Math.min(start, source.byteLength));
    const clampedLen = Math.max(0, Math.min(length, source.byteLength - clampedStart));
    return new Uint8Array(source, clampedStart, clampedLen);
  }

  return {
    startReadAhead() {},
    async readRetainedRange(index, start, length, missBytes = length) {
      return /** @type {ArrayBuffer | null} */ (await readRetainedSlice(index, start, length, missBytes, true));
    },
    async readRetainedRangeView(index, start, length, missBytes = length) {
      return /** @type {Uint8Array | null} */ (await readRetainedSlice(index, start, length, missBytes, false));
    },
    releaseRetainedSources() {
      released = true; if (rg) rg.released = true;
      for (const entry of [...retained.values()]) drop(entry, 'released');
      const canceled = onRelease?.();
      if (!Array.isArray(canceled)) return;
      for (const path of canceled) {
        const entry = unsettledEntries.get(path);
        if (!entry || entry.settled) continue;
        entry.settled = true; unsettledEntries.delete(path);
        inFlightShards = Math.max(0, inFlightShards - 1); droppedInFlightBytes = Math.max(0, droppedInFlightBytes - entry.size);
        if (rg) { rg.inFlightCount = Math.max(0, rg.inFlightCount - 1); rg.inFlightBytes = Math.max(0, rg.inFlightBytes - entry.size); }
        if (verifiedSourceTasks.get(path) === entry.verified) verifiedSourceTasks.delete(path);
      }
    },
  };
}

/** Reads the last byte of every shard. Batches keep a remote host from costing a round trip each.
 * @type {import('./artifact-range-loaders.js').listUnreadableShards} */
export async function listUnreadableShards(shardSources, readRange, telemetry = null) {
  const lc = telemetry?.logicalCounters ?? null;
  const lg = telemetry?.logicalGauges ?? null;
  /** @param {{ path: string, size: number }} descriptor */
  const check = async ({ path, size }) => {
    const length = size > 0 ? 1 : 0;
    if (lc && lg) {
      lc.preflightReadCount += 1;
      lc.preflightReadBytes += length;
      lg.pendingOps += 1;
    }
    try {
      const tail = await readRange(path, Math.max(0, size - 1), length);
      return size > 0 && tail.byteLength < 1 ? `${path}: expected at least ${size} bytes` : null;
    } catch (error) {
      if (lc) lc.failedReadCount += 1;
      return `${path}: ${error instanceof Error ? error.message : String(error)}`;
    } finally {
      if (lg) lg.pendingOps = Math.max(0, lg.pendingOps - 1);
    }
  };
  /** @type {string[]} */
  const failures = [];
  for (let start = 0; start < shardSources.length; start += PREFLIGHT_CONCURRENCY) {
    const batch = await Promise.all(shardSources.slice(start, start + PREFLIGHT_CONCURRENCY).map(check));
    for (const failure of batch) if (failure !== null) failures.push(failure);
  }
  return failures;
}

/** Exact range contracts for path-backed RDRR shards.
 * @type {import('./artifact-range-loaders.js').createArtifactRangeLoaders} */
export function createArtifactRangeLoaders({
  shardSources,
  readRange,
  readInto,
  streamRange = null,
  ensureVerifiedSource,
  readRetainedRange,
  readRetainedRangeView = null,
  telemetry = null,
  defaultStreamChunkBytes = DEFAULT_STREAM_CHUNK_BYTES,
}) {
  const lc = telemetry?.logicalCounters ?? null;
  const lg = telemetry?.logicalGauges ?? null;

  /** @type {NonNullable<import('./artifact-storage-context.js').ArtifactStorageContext['loadShardRange']>} */
  const loadShardRange = async (index, offset = 0, length = null) => {
    const descriptor = shardSources[index];
    if (!descriptor) {
      throw new Error(`Artifact shard index out of bounds: ${index}`);
    }
    const start = normalizePositiveInteger(offset, `artifact shard offset (${index})`);
    const maxLength = Math.max(0, descriptor.size - start);
    const requested = length == null
      ? maxLength
      : Math.min(maxLength, normalizePositiveInteger(length, `artifact shard length (${index})`));
    if (requested <= 0) {
      return new ArrayBuffer(0);
    }
    const retained = await readRetainedRange(index, start, requested);
    if (retained) return retained;
    await ensureVerifiedSource(descriptor.path);
    if (lc && lg) {
      lc.fallbackRangeReadCount += 1;
      lc.fallbackRangeReadBytes += requested;
      lg.pendingOps += 1;
    }
    try {
      const payload = await readRange(descriptor.path, start, requested);
      return toArrayBuffer(payload, `readRange(${descriptor.path})`);
    } catch (error) {
      if (lc) lc.failedReadCount += 1;
      throw error;
    } finally {
      if (lg) lg.pendingOps = Math.max(0, lg.pendingOps - 1);
    }
  };

  /** @type {import('./artifact-storage-context.js').ArtifactStorageContext['loadShardRangeInto']} */
  const loadShardRangeInto = readInto ? async (index, offset, destination) => {
    const descriptor = shardSources[index];
    if (!descriptor) throw new Error(`Artifact shard index out of bounds: ${index}`);
    const start = normalizePositiveInteger(offset, `artifact shard offset (${index})`);
    if (!(destination instanceof Uint8Array) || !Number.isSafeInteger(start + destination.byteLength)
      || start + destination.byteLength > descriptor.size) {
      throw new Error('Artifact readInto destination exceeds the declared shard range.');
    }
    const retained = readRetainedRangeView
      ? await readRetainedRangeView(index, start, destination.byteLength)
      : await readRetainedRange(index, start, destination.byteLength);
    if (retained) {
      if (retained.byteLength !== destination.byteLength) {
        throw new Error(`Artifact readInto short read: ${retained.byteLength} of ${destination.byteLength}.`);
      }
      Uint8Array.prototype.set.call(destination, retained instanceof Uint8Array ? retained : new Uint8Array(retained));
      return destination.byteLength;
    }
    await ensureVerifiedSource(descriptor.path);
    if (lc && lg) {
      lc.fallbackReadIntoCount += 1;
      lc.fallbackReadIntoBytes += destination.byteLength;
      lg.pendingOps += 1;
    }
    try {
      const count = await readInto(descriptor.path, start, destination);
      if (count !== destination.byteLength) throw new Error(`Artifact readInto short read: ${count} of ${destination.byteLength}.`);
      return count;
    } catch (error) {
      if (lc) lc.failedReadCount += 1;
      throw error;
    } finally {
      if (lg) lg.pendingOps = Math.max(0, lg.pendingOps - 1);
    }
  } : null;

  /** @type {NonNullable<import('./artifact-storage-context.js').ArtifactStorageContext['streamShardRange']>} */
  const streamShardRange = async function* (index, offset = 0, length = null, streamOptions = {}) {
    const descriptor = shardSources[index];
    if (!descriptor) {
      throw new Error(`Artifact shard index out of bounds: ${index}`);
    }
    const start = normalizePositiveInteger(offset, `artifact shard stream offset (${index})`);
    const maxLength = Math.max(0, descriptor.size - start);
    const requested = length == null
      ? maxLength
      : Math.min(maxLength, normalizePositiveInteger(length, `artifact shard stream length (${index})`));
    if (requested <= 0) {
      return;
    }

    const chunkBytesRaw = Number(streamOptions?.chunkBytes);
    const chunkBytes = Number.isFinite(chunkBytesRaw) && chunkBytesRaw > 0
      ? Math.floor(chunkBytesRaw)
      : defaultStreamChunkBytes;
    const borrowRetainedView = streamOptions?.borrowRetainedView === true && typeof readRetainedRangeView === 'function';
    let produced = 0;
    while (produced < requested) {
      const nextLength = Math.min(chunkBytes, requested - produced);
      const missBytes = streamRange ? requested - produced : nextLength;
      /** @type {ArrayBuffer | Uint8Array | null} */
      let payload = borrowRetainedView
        ? await readRetainedRangeView(index, start + produced, nextLength, missBytes)
        : await readRetainedRange(index, start + produced, nextLength, missBytes);
      if (!payload) {
        await ensureVerifiedSource(descriptor.path);
        if (streamRange) {
          const remaining = requested - produced;
          if (lc && lg) {
            lc.fallbackStreamRemainderCount += 1;
            lc.fallbackStreamRemainderBytes += remaining;
            lg.pendingOps += 1;
          }
          try {
            for await (const chunk of streamRange(descriptor.path, start + produced, remaining, streamOptions)) {
              yield toUint8Array(chunk, `streamRange(${descriptor.path})`);
            }
            return;
          } catch (error) {
            if (lc) lc.failedReadCount += 1;
            throw error;
          } finally {
            if (lg) lg.pendingOps = Math.max(0, lg.pendingOps - 1);
          }
        }
        if (lc && lg) {
          lc.fallbackRangeReadCount += 1;
          lc.fallbackRangeReadBytes += nextLength;
          lg.pendingOps += 1;
        }
        try {
          payload = await readRange(descriptor.path, start + produced, nextLength);
        } catch (error) {
          if (lc) lc.failedReadCount += 1;
          throw error;
        } finally {
          if (lg) lg.pendingOps = Math.max(0, lg.pendingOps - 1);
        }
      }
      const bytes = toUint8Array(payload, `readRange(${descriptor.path})`);
      if (bytes.byteLength <= 0) {
        break;
      }
      produced += bytes.byteLength;
      yield bytes;
      if (bytes.byteLength < nextLength) break;
    }
  };

  return { loadShardRange, loadShardRangeInto, streamShardRange };
}
