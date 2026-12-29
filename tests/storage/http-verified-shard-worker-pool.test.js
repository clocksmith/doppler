import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

import {
  createArtifactStorageContext,
  createHttpArtifactStorageContext,
} from '../../src/storage/artifact-storage-context.js';
import {
  createHttpVerifiedShardWorkerPool,
  resolveHttpShardUrl,
  resolveHttpVerifiedShardWorkerCount,
  WORKER_POOL_UNAVAILABLE_CODE,
} from '../../src/storage/http-verified-shard-worker-pool.js';

const sha256Hex = (bytes) => createHash('sha256').update(bytes).digest('hex');
const makeShard = (seed, len = 64) => Uint8Array.from({ length: len }, (_, i) => (i * 19 + seed * 7 + 3) & 255);

// ---------------------------------------------------------------------------
// 1. Direct execution of src/storage/http-verified-shard.worker.js contract
// ---------------------------------------------------------------------------
{
  const workerSource = readFileSync(
    new URL('../../src/storage/http-verified-shard.worker.js', import.meta.url),
    'utf8'
  );
  const runWorkerScript = async (request, mockFetch) => {
    const posted = [];
    const selfObj = {
      onmessage: null,
      postMessage(msg, transfer = []) {
        posted.push({ msg, transfer });
      },
    };
    const sandbox = {
      self: selfObj,
      fetch: mockFetch,
      crypto: globalThis.crypto,
      ArrayBuffer,
      Uint8Array,
      Error,
      Number,
      String,
      Array,
    };
    vm.runInNewContext(workerSource, sandbox, { filename: 'http-verified-shard.worker.js' });
    assert.equal(typeof selfObj.onmessage, 'function', 'worker must register self.onmessage');
    selfObj.onmessage({ data: request });
    for (let i = 0; i < 100 && !posted.some((p) => typeof p.msg.ok === 'boolean'); i += 1) {
      await new Promise((r) => setTimeout(r, 2));
    }
    const finalReply = posted.find((p) => typeof p.msg.ok === 'boolean');
    assert.ok(finalReply, 'worker must post a final reply');
    assert.equal(posted[0].msg.event, 'fetch-start', 'worker must signal fetch-start before fetch');
    assert.equal(posted.length, 2, 'worker must emit fetch-start followed by one final reply');
    return finalReply;
  };

  const shard = makeShard(1, 64);
  const expectedHash = sha256Hex(shard);

  // 206 success with zero-copy ArrayBuffer transfer and no-store + Range header.
  {
    const seen = [];
    const { msg, transfer } = await runWorkerScript(
      { id: 1, url: 'https://cdn.invalid/m/s0.bin', path: 's0.bin', offset: 0, length: 64, expectedHash },
      async (url, init) => {
        seen.push({ url, init });
        return { ok: true, status: 206, arrayBuffer: async () => shard.slice().buffer };
      }
    );
    assert.equal(msg.ok, true);
    assert.equal(msg.id, 1);
    assert.equal(msg.status, 206);
    assert.equal(msg.rawByteLength, 64);
    assert.equal(msg.byteLength, 64);
    assert.equal(transfer.length, 1);
    assert.equal(transfer[0], msg.buffer, 'verified buffer must be transferred zero-copy');
    assert.deepEqual(new Uint8Array(msg.buffer), shard);
    assert.equal(seen[0].init.cache, 'no-store');
    assert.equal(seen[0].init.headers.Range, 'bytes=0-63');
  }

  // Ignored-Range HTTP 200 response larger than requested range: slices exact range and reports rawByteLength.
  {
    const padded = new Uint8Array(96);
    padded.set(shard, 16);
    const { msg, transfer } = await runWorkerScript(
      { id: 2, url: 'https://cdn.invalid/m/s0.bin', path: 's0.bin', offset: 16, length: 64, expectedHash },
      async () => ({ ok: true, status: 200, arrayBuffer: async () => padded.slice().buffer })
    );
    assert.equal(msg.ok, true);
    assert.equal(msg.status, 200);
    assert.equal(msg.rawByteLength, 96);
    assert.equal(msg.byteLength, 64);
    assert.equal(transfer[0], msg.buffer);
    assert.deepEqual(new Uint8Array(msg.buffer), shard);
  }

  // 1-bit SHA-256 mismatch: httpCompleted=true, ok=false, zero transfer.
  {
    const bad = shard.slice();
    bad[11] ^= 1;
    const { msg, transfer } = await runWorkerScript(
      { id: 3, url: 'https://cdn.invalid/m/s0.bin', path: 's0.bin', offset: 0, length: 64, expectedHash },
      async () => ({ ok: true, status: 206, arrayBuffer: async () => bad.buffer })
    );
    assert.equal(msg.ok, false);
    assert.equal(msg.httpCompleted, true);
    assert.equal(msg.status, 206);
    assert.equal(msg.rawByteLength, 64);
    assert.equal(transfer.length, 0);
    assert.match(msg.error.message, /Artifact shard hash mismatch for s0\.bin/);
  }

  // Short read: httpCompleted=true, ok=false, zero transfer.
  {
    const { msg, transfer } = await runWorkerScript(
      { id: 4, url: 'https://cdn.invalid/m/s0.bin', path: 's0.bin', offset: 0, length: 64, expectedHash },
      async () => ({ ok: true, status: 206, arrayBuffer: async () => shard.slice(0, 60).buffer })
    );
    assert.equal(msg.ok, false);
    assert.equal(msg.httpCompleted, true);
    assert.equal(msg.rawByteLength, 60);
    assert.equal(transfer.length, 0);
    assert.match(msg.error.message, /short read for verification/);
  }

  // HTTP 500 error: httpCompleted=false, ok=false.
  {
    const { msg, transfer } = await runWorkerScript(
      { id: 5, url: 'https://cdn.invalid/m/s0.bin', path: 's0.bin', offset: 0, length: 64, expectedHash },
      async () => ({ ok: false, status: 500, arrayBuffer: async () => new ArrayBuffer(0) })
    );
    assert.equal(msg.ok, false);
    assert.equal(msg.httpCompleted, false);
    assert.equal(transfer.length, 0);
    assert.match(msg.error.message, /Failed to fetch .*500/);
  }
}

// ---------------------------------------------------------------------------
// 2. Caller-thread URL resolution & worker count sizing
// ---------------------------------------------------------------------------
{
  const prevDoc = globalThis.document;
  const prevLoc = globalThis.location;
  try {
    globalThis.document = { baseURI: 'https://app.invalid/nested/page.html' };
    assert.equal(resolveHttpShardUrl('/models/qwen35b', 'shard_00000.bin'), 'https://app.invalid/models/qwen35b/shard_00000.bin');
    assert.equal(resolveHttpShardUrl('weights', 'shard_00000.bin'), 'https://app.invalid/nested/weights/shard_00000.bin');
    assert.equal(resolveHttpShardUrl('https://cdn.invalid/m', 's0.bin'), 'https://cdn.invalid/m/s0.bin');
  } finally {
    if (prevDoc === undefined) delete globalThis.document; else globalThis.document = prevDoc;
    if (prevLoc === undefined) delete globalThis.location; else globalThis.location = prevLoc;
  }
  assert.equal(resolveHttpVerifiedShardWorkerCount(3), 3);
  assert.throws(() => resolveHttpVerifiedShardWorkerCount(0), /positive safe integer/);
  const origNavDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  try {
    for (const [hw, expected] of [[undefined, 2], [1, 2], [4, 2], [8, 4], [11, 5], [12, 6], [32, 6]]) {
      Object.defineProperty(globalThis, 'navigator', {
        configurable: true,
        writable: true,
        value: hw === undefined ? {} : { hardwareConcurrency: hw },
      });
      assert.equal(resolveHttpVerifiedShardWorkerCount(), expected, `hardwareConcurrency=${hw} -> ${expected}`);
      assert.equal(resolveHttpVerifiedShardWorkerCount(5), 5, 'explicit maxWorkers override stays separate');
    }
  } finally {
    if (origNavDesc) Object.defineProperty(globalThis, 'navigator', origNavDesc);
    else delete globalThis.navigator;
  }
}

// Helper: controllable mock Worker factory that runs real SHA-256 verification.
function createMockWorkerHarness(shardMap, options = {}) {
  const created = [];
  const messagesSeen = [];
  let maxConcurrent = 0;
  let active = 0;
  const spawn = () => {
    if (options.throwOnSpawn?.(created.length)) {
      throw new Error('CSP blocked module worker');
    }
    const worker = {
      id: created.length,
      terminated: false,
      onmessage: null,
      onerror: null,
      onmessageerror: null,
      terminate() {
        this.terminated = true;
      },
      postMessage(req) {
        messagesSeen.push({ workerId: this.id, req });
        active += 1;
        maxConcurrent = Math.max(maxConcurrent, active);
        const run = async () => {
          try {
            if (options.onWorkerMessage) {
              await options.onWorkerMessage(worker, req);
              return;
            }
            if (options.delayMs) await new Promise((r) => setTimeout(r, options.delayMs));
            if (worker.terminated) return;
            const entry = shardMap[req.path];
            if (!entry) {
              worker.onmessage?.({ data: { id: req.id, ok: false, httpCompleted: false, status: 404, rawByteLength: 0, error: { name: 'Error', message: `Failed to fetch ${req.url}: 404` } } });
              return;
            }
            const status = entry.status ?? 206;
            const raw = entry.bytes.slice();
            if (raw.byteLength !== req.length) {
              worker.onmessage?.({ data: { id: req.id, ok: false, httpCompleted: true, status, rawByteLength: raw.byteLength, error: { name: 'Error', message: `Artifact shard short read for verification (${req.path}): expected=${req.length}, got=${raw.byteLength}.` } } });
              return;
            }
            const digest = sha256Hex(raw);
            if (digest !== req.expectedHash) {
              worker.onmessage?.({ data: { id: req.id, ok: false, httpCompleted: true, status, rawByteLength: raw.byteLength, error: { name: 'Error', message: `Artifact shard hash mismatch for ${req.path}. Expected ${req.expectedHash}, got ${digest}.` } } });
              return;
            }
            const buf = raw.buffer;
            worker.onmessage?.({ data: { id: req.id, ok: true, status, rawByteLength: raw.byteLength, byteLength: raw.byteLength, buffer: buf } });
            // Optionally emit a duplicate late reply to test guard.
            if (options.emitDuplicateReply) {
              worker.onmessage?.({ data: { id: req.id, ok: true, status, rawByteLength: raw.byteLength, byteLength: raw.byteLength, buffer: raw.slice().buffer } });
            }
          } finally {
            active = Math.max(0, active - 1);
          }
        };
        queueMicrotask(() => { void run(); });
      },
    };
    created.push(worker);
    return worker;
  };
  return { spawn, created, messagesSeen, getMaxConcurrent: () => maxConcurrent };
}

// ---------------------------------------------------------------------------
// 3. 35B shard access pattern (7..10, 11..20, 0..6): 4 workers saturated,
//    0 unused prefetches, 0 evictions, 0 repeat lookahead drift, relative URLs
// ---------------------------------------------------------------------------
{
  const shards = Array.from({ length: 21 }, (_, i) => makeShard(i + 10, 64));
  const shardMap = Object.fromEntries(shards.map((b, i) => [`s${i}.bin`, { bytes: b, status: 206 }]));
  const manifest = {
    modelId: 'ws6a-35b-pattern',
    hashAlgorithm: 'sha256',
    shards: shards.map((b, i) => ({ filename: `s${i}.bin`, size: 64, hash: sha256Hex(b) })),
  };
  const harness = createMockWorkerHarness(shardMap, { delayMs: 2, emitDuplicateReply: true });
  const prevDoc = globalThis.document;
  const origFetch = globalThis.fetch;
  let mainThreadShardFetches = 0;
  let preflightCalls = 0;
  globalThis.document = { baseURI: 'https://edge.invalid/demo/index.html' };
  globalThis.fetch = async (url, init = {}) => {
    const name = String(url).split('/').pop();
    if (init?.headers?.Range === 'bytes=63-63') {
      preflightCalls += 1;
      return { ok: true, status: 206, arrayBuffer: async () => shardMap[name].bytes.slice(63, 64).buffer };
    }
    mainThreadShardFetches += 1;
    return { ok: true, status: 206, arrayBuffer: async () => shardMap[name].bytes.slice().buffer };
  };
  try {
    const ctx = createHttpArtifactStorageContext('/models/qwen35b', manifest, {
      verifyHashes: true,
      retainedVerifiedBytes: 640, // 10 shards
      retainedReadAhead: true,
      workerSpawn: harness.spawn,
      workerMaxCount: 6,
    });
    // Preflight isolation: preflight stays on main thread and spawns 0 workers.
    await ctx.preflight();
    assert.equal(preflightCalls, 21);
    assert.equal(harness.created.length, 0, 'preflight must not spawn verification workers');

    // startReadAhead must not blindly seed shard 0.
    ctx.startReadAhead();
    assert.equal(harness.messagesSeen.length, 0, 'startReadAhead must not blindly prefetch shard 0');

    // Multiple slices on demanded shard 7 must NOT cause lookahead drift beyond depth 5 ([8..12]).
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(7, 0, 16)), shards[7].slice(0, 16));
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(7, 16, 16)), shards[7].slice(16, 32));
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(7, 32, 32)), shards[7].slice(32, 64));
    assert.deepEqual(
      harness.messagesSeen.map((m) => m.req.path),
      ['s7.bin', 's8.bin', 's9.bin', 's10.bin', 's11.bin', 's12.bin'],
      'repeated slices on shard 7 must keep lookahead bounded to depth 5 ([8..12])'
    );
    // Relative model root resolved on caller thread against document.baseURI!
    assert.equal(harness.messagesSeen[0].req.url, 'https://edge.invalid/models/qwen35b/s7.bin');

    // Finish embeddings (8..10), layers (11..20), then final weights (0..6).
    const order = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 0, 1, 2, 3, 4, 5, 6];
    for (const idx of order) {
      // Mix caller-owned loadShardRange and borrowed streamShardRange views.
      const a = new Uint8Array(await ctx.loadShardRange(idx, 0, 32));
      assert.deepEqual(a, shards[idx].slice(0, 32));
      a.fill(0); // mutating caller-owned slice must not corrupt retained shard
      const chunks = [];
      for await (const view of ctx.streamShardRange(idx, 32, 32, { chunkBytes: 32, borrowRetainedView: true })) {
        chunks.push(...view);
      }
      assert.deepEqual(chunks, [...shards[idx].slice(32, 64)]);
    }

    ctx.releaseRetainedSources();
    const snap = ctx.getStorageTelemetry();
    assert.equal(mainThreadShardFetches, 0, 'all 21 retained SHA-256 shards must verify on workers');
    assert.equal(harness.created.length, 6, 'bounded to maxWorkers=6');
    assert.ok(harness.created.every((w) => w.terminated), 'all idle workers must terminate on release');
    assert.equal(snap.retained.counters.evictedBeforeDemandShards, 0);
    assert.equal(snap.retained.counters.evictedPartiallyReadShards, 0);
    assert.equal(snap.retained.counters.unusedPrefetchShards, 0);
    assert.equal(snap.httpTransport.counters.preflightRequestsIssued, 21);
    assert.equal(snap.httpTransport.counters.dataRequestsIssued, 21);
    assert.equal(snap.httpTransport.counters.workerVerifiedRequests, 21);
    assert.equal(snap.httpTransport.counters.workerVerifiedBytes, 21 * 64);
    assert.equal(snap.httpTransport.counters.workerFallbackRequests, 0);
    assert.equal(snap.httpTransport.counters.partial206Responses, 42); // 21 preflight + 21 data
    assert.equal(snap.httpTransport.counters.failedRequests, 0);
    assert.equal(snap.httpTransport.gauges.pendingRequests, 0);
    assert.equal(snap.httpTransport.gauges.workerLimit, 6);
    assert.equal(snap.httpTransport.gauges.peakWorkerInFlight, 6);
    assert.equal(snap.retained.gauges.inFlightCount, 0);
    assert.equal(snap.retained.gauges.residentBytes, 0);

    // Tight budget clamp: with 256 B cap (4 x 64 B shards) and 6 workers, demanding s0
    // automatically clamps depth-5 lookahead to 3 prefetches (s1..s3) with 0 evictions!
    const clampHarness = createMockWorkerHarness(shardMap, { delayMs: 2 });
    const ctxClamp = createHttpArtifactStorageContext('/models/qwen35b', manifest, {
      verifyHashes: true,
      retainedVerifiedBytes: 256, // 4 shards max
      retainedReadAhead: true,
      workerSpawn: clampHarness.spawn,
      workerMaxCount: 6,
    });
    assert.deepEqual(new Uint8Array(await ctxClamp.loadShardRange(0, 0, 16)), shards[0].slice(0, 16));
    assert.deepEqual(
      clampHarness.messagesSeen.map((m) => m.req.path),
      ['s0.bin', 's1.bin', 's2.bin', 's3.bin'],
      'small maxBytes (4 shards) must automatically clamp depth-5 lookahead to 3 prefetches without eviction'
    );
    const clampSnap = ctxClamp.getStorageTelemetry();
    assert.equal(clampSnap.retained.counters.evictedBeforeDemandShards, 0);
    assert.equal(clampSnap.retained.counters.evictedPartiallyReadShards, 0);
    assert.equal(clampSnap.retained.gauges.peakReservedBytes, 256);
    ctxClamp.releaseRetainedSources();
  } finally {
    globalThis.fetch = origFetch;
    if (prevDoc === undefined) delete globalThis.document; else globalThis.document = prevDoc;
  }
}

// ---------------------------------------------------------------------------
// 4. Startup/CSP fallback (sync throw AND async onerror across 4 concurrent
//    shards) vs FAIL-CLOSED data mismatch + retry + mixed sha256/blake3
// ---------------------------------------------------------------------------
{
  const shards = [0, 1, 2, 3].map((i) => makeShard(40 + i, 64));
  const stored = Object.fromEntries(shards.map((b, i) => [`s${i}.bin`, b]));
  const manifest = {
    modelId: 'ws6a-startup-fallback',
    hashAlgorithm: 'sha256',
    shards: shards.map((b, i) => ({ filename: `s${i}.bin`, size: 64, hash: sha256Hex(b) })),
  };
  const origFetch = globalThis.fetch;
  let mainFetches = 0;
  let tamperS0 = false;
  globalThis.fetch = async (url) => {
    mainFetches += 1;
    const name = String(url).split('/').pop();
    const bytes = stored[name].slice();
    if (tamperS0 && name === 's0.bin') bytes[5] ^= 1;
    return { ok: true, status: 206, arrayBuffer: async () => bytes.buffer };
  };
  try {
    // 4a. Sync spawn() throw -> fallback still verifies SHA-256 (1-bit tamper fails closed!).
    const syncThrowHarness = createMockWorkerHarness({}, { throwOnSpawn: () => true });
    const ctxSync = createHttpArtifactStorageContext('https://cdn.invalid/m', manifest, {
      verifyHashes: true, retainedVerifiedBytes: 256, retainedReadAhead: false,
      workerSpawn: syncThrowHarness.spawn, workerMaxCount: 4,
    });
    tamperS0 = true;
    await assert.rejects(ctxSync.loadShardRange(0, 0, 8), /hash mismatch/);
    tamperS0 = false;
    assert.deepEqual(new Uint8Array(await ctxSync.loadShardRange(0, 0, 8)), shards[0].slice(0, 8));
    assert.equal(ctxSync.getStorageTelemetry().httpTransport.counters.workerFallbackRequests, 1);
    assert.equal(ctxSync.getStorageTelemetry().httpTransport.gauges.pendingRequests, 0);

    // 4b. Async startup worker.onerror across 4 concurrent shards -> ALL 4 fall back cleanly!
    mainFetches = 0;
    const asyncFailHarness = createMockWorkerHarness({}, {
      async onWorkerMessage(worker) {
        await new Promise((r) => setTimeout(r, 2));
        worker.onerror?.({ message: 'Failed to load worker module script (CSP)', preventDefault() {} });
      },
    });
    const ctxAsync = createHttpArtifactStorageContext('https://cdn.invalid/m', manifest, {
      verifyHashes: true, retainedVerifiedBytes: 512, retainedReadAhead: true,
      workerSpawn: asyncFailHarness.spawn, workerMaxCount: 4,
    });
    const [r0, r1, r2, r3] = await Promise.all([0, 1, 2, 3].map((i) => ctxAsync.loadShardRange(i, 0, 16)));
    assert.deepEqual(new Uint8Array(r0), shards[0].slice(0, 16));
    assert.deepEqual(new Uint8Array(r1), shards[1].slice(0, 16));
    assert.deepEqual(new Uint8Array(r2), shards[2].slice(0, 16));
    assert.deepEqual(new Uint8Array(r3), shards[3].slice(0, 16));
    assert.equal(mainFetches, 4);
    const asyncSnap = ctxAsync.getStorageTelemetry();
    assert.equal(asyncSnap.httpTransport.counters.requestsIssued, 4, 'startup CSP error before fetch-start must not inflate requestsIssued');
    assert.equal(asyncSnap.httpTransport.counters.failedRequests, 0, 'startup CSP error before fetch-start must not inflate failedRequests');
    assert.equal(asyncSnap.httpTransport.counters.workerFallbackRequests, 4);
    assert.equal(asyncSnap.httpTransport.gauges.pendingRequests, 0);
    ctxAsync.releaseRetainedSources();

    // 4b2. First-reply onmessageerror (no prior success) MUST fail closed — never trigger startup fallback!
    mainFetches = 0;
    const msgErrHarness = createMockWorkerHarness({}, {
      async onWorkerMessage(worker, req) {
        worker.onmessage?.({ data: { id: req.id, event: 'fetch-start' } });
        await new Promise((r) => setTimeout(r, 1));
        worker.onmessageerror?.({});
      },
    });
    const ctxMsgErr = createHttpArtifactStorageContext('https://cdn.invalid/m', manifest, {
      verifyHashes: true, retainedVerifiedBytes: 256, retainedReadAhead: false,
      workerSpawn: msgErrHarness.spawn, workerMaxCount: 2,
    });
    await assert.rejects(ctxMsgErr.loadShardRange(0, 0, 8), /deserialization failed/);
    assert.equal(mainFetches, 0, 'first-reply onmessageerror must fail closed and NEVER fall back to main thread');
    assert.equal(ctxMsgErr.getStorageTelemetry().httpTransport.counters.workerFallbackRequests, 0);
    assert.equal(ctxMsgErr.getStorageTelemetry().httpTransport.gauges.pendingRequests, 0);
    ctxMsgErr.releaseRetainedSources();

    // 4c. Data failure (SHA-256 mismatch on worker) FAILS CLOSED (never falls back!),
    //     counts completed HTTP + failed verification (NOT failedRequests!),
    //     all simultaneous waiters reject cleanly, and later retry succeeds.
    mainFetches = 0;
    const badS0 = shards[0].slice();
    badS0[9] ^= 1;
    const mutableMap = { 's0.bin': { bytes: badS0, status: 206 } };
    const mismatchHarness = createMockWorkerHarness(mutableMap, { delayMs: 2 });
    const ctxMismatch = createHttpArtifactStorageContext('https://cdn.invalid/m', {
      modelId: 'ws6a-data-mismatch', hashAlgorithm: 'sha256',
      shards: [{ filename: 's0.bin', size: 64, hash: sha256Hex(shards[0]) }],
    }, {
      verifyHashes: true, retainedVerifiedBytes: 256, retainedReadAhead: false,
      workerSpawn: mismatchHarness.spawn, workerMaxCount: 2,
    });
    const waiters = await Promise.allSettled([
      ctxMismatch.loadShardRange(0, 0, 8),
      ctxMismatch.loadShardRange(0, 8, 8),
      ctxMismatch.loadShardRange(0, 16, 8),
    ]);
    for (const outcome of waiters) {
      assert.equal(outcome.status, 'rejected');
      assert.match(String(outcome.reason), /hash mismatch/);
    }
    assert.equal(mainFetches, 0, 'hash mismatch must fail closed and NEVER fall back to main thread');
    const badSnap = ctxMismatch.getStorageTelemetry();
    assert.equal(badSnap.httpTransport.counters.responsesCompleted, 1);
    assert.equal(badSnap.httpTransport.counters.partial206Responses, 1);
    assert.equal(badSnap.httpTransport.counters.rawBodyBytesReceived, 64);
    assert.equal(badSnap.httpTransport.counters.failedRequests, 0, 'digest mismatch after HTTP body is NOT a failed HTTP request');
    assert.equal(badSnap.logicalIo.counters.failedVerifyCount, 1);
    assert.equal(badSnap.httpTransport.gauges.pendingRequests, 0);
    // Retry with valid bytes succeeds cleanly (no stale verifiedSourceTasks entry).
    mutableMap['s0.bin'] = { bytes: shards[0], status: 206 };
    assert.deepEqual(new Uint8Array(await ctxMismatch.loadShardRange(0, 0, 8)), shards[0].slice(0, 8));
    assert.equal(ctxMismatch.getStorageTelemetry().httpTransport.counters.workerVerifiedRequests, 1);
    ctxMismatch.releaseRetainedSources();

    // 4d. Mixed manifest (sha256 + blake3) gates worker strictly per-descriptor.
    const blakeVectors = JSON.parse(readFileSync(new URL('./blake3-vectors.json', import.meta.url), 'utf8'));
    const b3Bytes = Uint8Array.from({ length: 65 }, (_, i) => i);
    const b3Hash = blakeVectors.cases.find((row) => row.length === 65).hex;
    stored['b3.bin'] = b3Bytes;
    const mixedHarness = createMockWorkerHarness({ 's0.bin': { bytes: shards[0], status: 206 } });
    const ctxMixed = createHttpArtifactStorageContext('https://cdn.invalid/m', {
      modelId: 'ws6a-mixed-alg', hashAlgorithm: 'sha256',
      shards: [
        { filename: 's0.bin', size: 64, hash: sha256Hex(shards[0]), hashAlgorithm: 'sha256' },
        { filename: 'b3.bin', size: 65, hash: b3Hash, hashAlgorithm: 'blake3' },
      ],
    }, {
      verifyHashes: true, retainedVerifiedBytes: 256, retainedReadAhead: false,
      workerSpawn: mixedHarness.spawn, workerMaxCount: 2,
    });
    assert.deepEqual(new Uint8Array(await ctxMixed.loadShardRange(0, 0, 8)), shards[0].slice(0, 8));
    assert.deepEqual(new Uint8Array(await ctxMixed.loadShardRange(1, 0, 8)), b3Bytes.slice(0, 8));
    const mixedSnap = ctxMixed.getStorageTelemetry();
    assert.equal(mixedSnap.httpTransport.counters.workerVerifiedRequests, 1);
    assert.equal(mixedSnap.httpTransport.counters.dataRequestsIssued, 2);
    ctxMixed.releaseRetainedSources();

    // 4e. Missing shard hash fails closed BEFORE spawning any worker.
    const noHashHarness = createMockWorkerHarness({});
    const ctxNoHash = createHttpArtifactStorageContext('https://cdn.invalid/m', {
      modelId: 'ws6a-no-hash', hashAlgorithm: 'sha256',
      shards: [{ filename: 's0.bin', size: 64, hash: null }],
    }, {
      verifyHashes: true, retainedVerifiedBytes: 256, retainedReadAhead: false,
      workerSpawn: noHashHarness.spawn, workerMaxCount: 2,
    });
    await assert.rejects(ctxNoHash.loadShardRange(0, 0, 8), /missing a hash digest/);
    assert.equal(noHashHarness.created.length, 0);
    ctxNoHash.releaseRetainedSources();
  } finally {
    globalThis.fetch = origFetch;
  }
}

// ---------------------------------------------------------------------------
// 5. Release vs Close mid-flight: already-started demand finishes across
//    releaseRetainedSources(), prefetches & queued tasks cancel immediately,
//    no pool resurrection, hard close() terminates everything immediately.
// ---------------------------------------------------------------------------
{
  const shards = [0, 1, 2, 3].map((i) => makeShard(80 + i, 64));
  const pendingByPath = new Map();
  const harness = createMockWorkerHarness({}, {
    async onWorkerMessage(worker, req) {
      await new Promise((resolve) => { pendingByPath.set(req.path, { worker, req, resolve }); });
      if (worker.terminated) return;
      const idx = Number(req.path.slice(1, -4));
      const buf = shards[idx].slice().buffer;
      worker.onmessage?.({ data: { id: req.id, ok: true, status: 206, rawByteLength: 64, byteLength: 64, buffer: buf } });
    },
  });
  const origFetch = globalThis.fetch;
  let postReleaseMainFetches = 0;
  globalThis.fetch = async (url, init = {}) => {
    postReleaseMainFetches += 1;
    const idx = Number(String(url).split('/').pop().slice(1, -4));
    const match = /^bytes=(\d+)-(\d+)$/.exec(String(init?.headers?.Range || ''));
    const start = match ? Number(match[1]) : 0;
    const end = match ? Number(match[2]) : shards[idx].length - 1;
    return { ok: true, status: 206, arrayBuffer: async () => shards[idx].slice(start, end + 1).buffer };
  };
  try {
    const ctx = createHttpArtifactStorageContext('https://cdn.invalid/m', {
      modelId: 'ws6a-release-midflight', hashAlgorithm: 'sha256',
      shards: shards.map((b, i) => ({ filename: `s${i}.bin`, size: 64, hash: sha256Hex(b) })),
    }, {
      verifyHashes: true, retainedVerifiedBytes: 512, retainedReadAhead: true,
      workerSpawn: harness.spawn, workerMaxCount: 2, // 2 workers: s0 (demand) & s1 (prefetch) active; s2 & s3 queued!
    });
    // Start demand s0 -> queues s1, s2, s3; workers pick up s0 (demand) and s1 (prefetch).
    const p0 = ctx.loadShardRange(0, 0, 8);
    // Join a second simultaneous demand on s0 before settlement.
    const p0b = ctx.loadShardRange(0, 8, 8);
    for (let i = 0; i < 20 && pendingByPath.size < 2; i += 1) await new Promise((r) => setTimeout(r, 2));
    assert.equal(pendingByPath.has('s0.bin'), true);
    assert.equal(pendingByPath.has('s1.bin'), true);
    assert.equal(harness.created.length, 2);

    // releaseRetainedSources(): s1 (un-demanded prefetch) terminates immediately,
    // s2 & s3 (queued) cancel immediately, s0 (active demand) stays alive to finish!
    ctx.releaseRetainedSources();
    const s0Entry = pendingByPath.get('s0.bin');
    const s1Entry = pendingByPath.get('s1.bin');
    assert.equal(s1Entry.worker.terminated, true, 'in-flight un-demanded prefetch worker must terminate on release');
    assert.equal(s0Entry.worker.terminated, false, 'already-started demand worker completes across release');

    // Finish s0: both waiters resolve, and s0 worker terminates immediately after reply.
    s0Entry.resolve();
    assert.deepEqual(new Uint8Array(await p0), shards[0].slice(0, 8));
    assert.deepEqual(new Uint8Array(await p0b), shards[0].slice(8, 16));
    assert.equal(s0Entry.worker.terminated, true, 'draining demand worker must terminate immediately on completion');

    // Pool must NEVER resurrect after release: subsequent reads fall back to main thread.
    const spawnedBefore = harness.created.length;
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(0, 16, 8)), shards[0].slice(16, 24));
    assert.equal(harness.created.length, spawnedBefore, 'worker pool must never resurrect after release');
    assert.equal(postReleaseMainFetches, 1);
    const snap = ctx.getStorageTelemetry();
    assert.equal(snap.httpTransport.gauges.pendingRequests, 0);
    assert.equal(snap.retained.gauges.inFlightCount, 0);
    assert.equal(snap.retained.gauges.residentBytes, 0);

    // Hard close(): immediately terminates even an active demand worker & rejects cleanly!
    const hardPending = new Map();
    const hardHarness = createMockWorkerHarness({}, {
      async onWorkerMessage(worker, req) {
        await new Promise((resolve) => { hardPending.set(req.path, { worker, resolve }); });
      },
    });
    const ctxHard = createHttpArtifactStorageContext('https://cdn.invalid/m', {
      modelId: 'ws6a-hard-close', hashAlgorithm: 'sha256',
      shards: shards.map((b, i) => ({ filename: `s${i}.bin`, size: 64, hash: sha256Hex(b) })),
    }, {
      verifyHashes: true, retainedVerifiedBytes: 512, retainedReadAhead: false,
      workerSpawn: hardHarness.spawn, workerMaxCount: 2,
    });
    const hardPromise = ctxHard.loadShardRange(0, 0, 8);
    for (let i = 0; i < 20 && !hardPending.has('s0.bin'); i += 1) await new Promise((r) => setTimeout(r, 2));
    await ctxHard.close();
    assert.equal(hardPending.get('s0.bin').worker.terminated, true, 'close() must terminate active demand workers immediately');
    await assert.rejects(hardPromise, /closed/);
    assert.equal(ctxHard.getStorageTelemetry().httpTransport.gauges.pendingRequests, 0);

    // 5b. Synchronous releaseRetainedSources() with 3 slow un-demanded prefetches (after fetch-start):
    // immediate synchronous telemetry snapshot MUST see pendingRequests=0, inFlightCount=0, pendingOps=0,
    // failedRequests=0, failedVerifyCount=0, failedRetainedShards=0 (and remain 0 after a tick)!
    const slowPrefetchHarness = createMockWorkerHarness({}, {
      async onWorkerMessage(worker, req) {
        worker.onmessage?.({ data: { id: req.id, event: 'fetch-start' } });
        if (req.path === 's0.bin') {
          const buf = shards[0].slice().buffer;
          worker.onmessage?.({ data: { id: req.id, ok: true, status: 206, rawByteLength: 64, byteLength: 64, buffer: buf } });
          return;
        }
        // Leave s1, s2, s3 in-flight until terminated by releaseRetainedSources.
        await new Promise(() => {});
      },
    });
    const ctxSyncRel = createHttpArtifactStorageContext('https://cdn.invalid/m', {
      modelId: 'ws6a-sync-release-cancel', hashAlgorithm: 'sha256',
      shards: shards.map((b, i) => ({ filename: `s${i}.bin`, size: 64, hash: sha256Hex(b) })),
    }, {
      verifyHashes: true, retainedVerifiedBytes: 512, retainedReadAhead: true,
      workerSpawn: slowPrefetchHarness.spawn, workerMaxCount: 4,
    });
    assert.deepEqual(new Uint8Array(await ctxSyncRel.loadShardRange(0, 0, 8)), shards[0].slice(0, 8));
    // Wait a tick so s1, s2, s3 all emit fetch-start before release.
    await new Promise((r) => setTimeout(r, 5));
    ctxSyncRel.releaseRetainedSources();
    const immediateSnap = ctxSyncRel.getStorageTelemetry();
    assert.equal(immediateSnap.httpTransport.gauges.pendingRequests, 0, 'immediate pendingRequests=0');
    assert.equal(immediateSnap.httpTransport.counters.failedRequests, 0, 'release-canceled prefetches are not failedRequests');
    assert.equal(immediateSnap.retained.gauges.inFlightCount, 0, 'immediate inFlightCount=0');
    assert.equal(immediateSnap.retained.counters.failedRetainedShards, 0, 'release-canceled prefetches are not failedRetainedShards');
    assert.equal(immediateSnap.logicalIo.gauges.pendingOps, 0, 'immediate pendingOps=0');
    assert.equal(immediateSnap.logicalIo.counters.failedVerifyCount, 0, 'release-canceled prefetches are not failedVerifyCount');
    await new Promise((r) => setTimeout(r, 5));
    const afterTickSnap = ctxSyncRel.getStorageTelemetry();
    assert.equal(afterTickSnap.logicalIo.counters.failedVerifyCount, 0);
    assert.equal(afterTickSnap.retained.counters.failedRetainedShards, 0);
    assert.equal(afterTickSnap.httpTransport.counters.failedRequests, 0);
    assert.equal(afterTickSnap.retained.gauges.inFlightCount, 0);
    assert.equal(afterTickSnap.logicalIo.gauges.pendingOps, 0);

    // 5c. Same-turn releaseRetainedSources() -> immediate loadShardRange(1, 0, 8):
    // must NOT leak canceled prefetch rejection, must NOT resurrect worker pool,
    // must succeed with verified main-thread bytes on valid shard AND fail closed on 1-bit tamper!
    for (const tamperS1 of [false, true]) {
      let sameTurnMainFetches = 0;
      const prevFetchSameTurn = globalThis.fetch;
      globalThis.fetch = async (url, init = {}) => {
        sameTurnMainFetches += 1;
        const idx = Number(String(url).split('/').pop().slice(1, -4));
        const match = /^bytes=(\d+)-(\d+)$/.exec(String(init?.headers?.Range || ''));
        const start = match ? Number(match[1]) : 0;
        const end = match ? Number(match[2]) : shards[idx].length - 1;
        const bytes = shards[idx].slice(start, end + 1);
        if (tamperS1 && idx === 1 && start <= 3 && end >= 3) bytes[3 - start] ^= 1;
        return { ok: true, status: 206, arrayBuffer: async () => bytes.buffer };
      };
      try {
        const stHarness = createMockWorkerHarness({}, {
          async onWorkerMessage(worker, req) {
            worker.onmessage?.({ data: { id: req.id, event: 'fetch-start' } });
            if (req.path === 's0.bin') {
              worker.onmessage?.({ data: { id: req.id, ok: true, status: 206, rawByteLength: 64, byteLength: 64, buffer: shards[0].slice().buffer } });
              return;
            }
            await new Promise(() => {});
          },
        });
        const ctxSameTurn = createHttpArtifactStorageContext('https://cdn.invalid/m', {
          modelId: `ws6a-same-turn-${tamperS1 ? 'tamper' : 'ok'}`, hashAlgorithm: 'sha256',
          shards: shards.map((b, i) => ({ filename: `s${i}.bin`, size: 64, hash: sha256Hex(b) })),
        }, {
          verifyHashes: true, retainedVerifiedBytes: 256, retainedReadAhead: true,
          workerSpawn: stHarness.spawn, workerMaxCount: 4,
        });
        assert.deepEqual(new Uint8Array(await ctxSameTurn.loadShardRange(0, 0, 8)), shards[0].slice(0, 8));
        await new Promise((r) => setTimeout(r, 5));
        const spawnedBeforeRelease = stHarness.created.length;
        // Same-turn release followed IMMEDIATELY (no tick!) by demand on previously prefetched s1:
        ctxSameTurn.releaseRetainedSources();
        if (tamperS1) {
          await assert.rejects(ctxSameTurn.loadShardRange(1, 0, 8), /hash mismatch/);
        } else {
          assert.deepEqual(new Uint8Array(await ctxSameTurn.loadShardRange(1, 0, 8)), shards[1].slice(0, 8));
        }
        assert.equal(stHarness.created.length, spawnedBeforeRelease, 'same-turn demand after release must never resurrect workers');
        assert.ok(sameTurnMainFetches >= 1, 'same-turn demand after release must verify via main thread');
      } finally {
        globalThis.fetch = prevFetchSameTurn;
      }
    }

    // 5d. FIFO-dropped in-flight prefetch canceled on releaseRetainedSources():
    // 128 B cap, hold s1 prefetch, sequentially demand s0, s2, s3 so s1 is FIFO-dropped while in flight;
    // releaseRetainedSources() must synchronously zero inFlightCount, inFlightBytes, pendingOps, pendingRequests!
    {
      const fifoHarness = createMockWorkerHarness({}, {
        async onWorkerMessage(worker, req) {
          worker.onmessage?.({ data: { id: req.id, event: 'fetch-start' } });
          if (req.path === 's1.bin') {
            await new Promise(() => {});
          }
          const idx = Number(req.path.slice(1, -4));
          worker.onmessage?.({ data: { id: req.id, ok: true, status: 206, rawByteLength: 64, byteLength: 64, buffer: shards[idx].slice().buffer } });
        },
      });
      const ctxFifoDrop = createHttpArtifactStorageContext('https://cdn.invalid/m', {
        modelId: 'ws6a-fifo-dropped-inflight-cancel', hashAlgorithm: 'sha256',
        shards: shards.map((b, i) => ({ filename: `s${i}.bin`, size: 64, hash: sha256Hex(b) })),
      }, {
        verifyHashes: true, retainedVerifiedBytes: 128, retainedReadAhead: true,
        workerSpawn: fifoHarness.spawn, workerMaxCount: 4,
      });
      assert.deepEqual(new Uint8Array(await ctxFifoDrop.loadShardRange(0, 0, 8)), shards[0].slice(0, 8));
      assert.deepEqual(new Uint8Array(await ctxFifoDrop.loadShardRange(2, 0, 8)), shards[2].slice(0, 8));
      assert.deepEqual(new Uint8Array(await ctxFifoDrop.loadShardRange(3, 0, 8)), shards[3].slice(0, 8));
      await new Promise((r) => setTimeout(r, 5));
      // s1 was FIFO-dropped while still in flight; release must synchronously settle it too!
      ctxFifoDrop.releaseRetainedSources();
      const syncSnap = ctxFifoDrop.getStorageTelemetry();
      assert.equal(syncSnap.retained.gauges.inFlightCount, 0, 'FIFO-dropped in-flight prefetch must settle synchronously on release');
      assert.equal(syncSnap.retained.gauges.inFlightBytes, 0, 'FIFO-dropped in-flight bytes must settle synchronously on release');
      assert.equal(syncSnap.logicalIo.gauges.pendingOps, 0);
      assert.equal(syncSnap.httpTransport.gauges.pendingRequests, 0);
      assert.equal(syncSnap.httpTransport.counters.failedRequests, 0);
      assert.equal(syncSnap.logicalIo.counters.failedVerifyCount, 0);
    }
  } finally {
    globalThis.fetch = origFetch;
  }
}

// ---------------------------------------------------------------------------
// 6. Pool unit edge cases: onmessageerror, mixed shard sizes, exact half-cap,
//    jump/backward demands, >4 concurrent callers, and zero unhandled rejections
// ---------------------------------------------------------------------------
{
  // onmessageerror after a prior success fails closed and terminates the worker.
  let calls = 0;
  const pool = createHttpVerifiedShardWorkerPool({
    maxWorkers: 1,
    spawn() {
      const worker = {
        terminated: false,
        onmessage: null,
        onerror: null,
        onmessageerror: null,
        terminate() { this.terminated = true; },
        postMessage(req) {
          calls += 1;
          queueMicrotask(() => {
            if (calls === 1) {
              worker.onmessage?.({ data: { id: req.id, ok: true, status: 206, rawByteLength: 4, byteLength: 4, buffer: new Uint8Array([1, 2, 3, 4]).buffer } });
            } else {
              worker.onmessageerror?.({});
            }
          });
        },
      };
      return worker;
    },
  });
  const okBuf = await pool.fetchAndVerify({ url: 'https://x/a', path: 'a', length: 4, expectedHash: '0'.repeat(64) });
  assert.equal(okBuf.byteLength, 4);
  await assert.rejects(
    pool.fetchAndVerify({ url: 'https://x/b', path: 'b', length: 4, expectedHash: '0'.repeat(64) }),
    (err) => err.code !== WORKER_POOL_UNAVAILABLE_CODE && /deserialization failed/.test(err.message)
  );
  pool.close();
  assert.equal(pool.getStats().activeWorkers, 0);

  // Zero-worker capacity loss Transition A:
  // maxWorkers=1, complete task 1, start task 2 with task 3 queued, fail task 2 via onmessageerror,
  // replacement spawn() throws -> task 2 fails closed, task 3 settles immediately (never hangs!),
  // unavailable=true, activeWorkers=0, queuedTasks=0, and future requests settle immediately.
  {
    let spawnCount = 0;
    let hookStarts = 0, hookCompletes = 0, hookErrors = 0;
    const hooks = {
      onStart() { hookStarts += 1; },
      onComplete() { hookCompletes += 1; },
      onError() { hookErrors += 1; },
    };
    const poolA = createHttpVerifiedShardWorkerPool({
      maxWorkers: 1,
      httpHooks: hooks,
      spawn() {
        spawnCount += 1;
        if (spawnCount > 1) throw new Error('replacement spawn refused');
        const worker = {
          terminated: false, onmessage: null, onerror: null, onmessageerror: null,
          terminate() { this.terminated = true; },
          postMessage(req) {
            queueMicrotask(() => {
              worker.onmessage?.({ data: { id: req.id, event: 'fetch-start' } });
              if (req.id === 1) {
                worker.onmessage?.({ data: { id: req.id, ok: true, status: 206, rawByteLength: 4, byteLength: 4, buffer: new Uint8Array([1, 2, 3, 4]).buffer } });
              } else {
                worker.onmessageerror?.({});
              }
            });
          },
        };
        return worker;
      },
    });
    assert.equal((await poolA.fetchAndVerify({ url: 'https://x/1', path: '1', length: 4, expectedHash: '0'.repeat(64) })).byteLength, 4);
    const p2 = poolA.fetchAndVerify({ url: 'https://x/2', path: '2', length: 4, expectedHash: '0'.repeat(64) });
    const p3 = poolA.fetchAndVerify({ url: 'https://x/3', path: '3', length: 4, expectedHash: '0'.repeat(64) });
    const [r2, r3] = await Promise.allSettled([p2, p3]);
    assert.equal(r2.status, 'rejected');
    assert.notEqual(r2.reason?.code, WORKER_POOL_UNAVAILABLE_CODE, 'post-startup failed active task must fail closed');
    assert.equal(r3.status, 'rejected');
    assert.equal(r3.reason?.code, WORKER_POOL_UNAVAILABLE_CODE, 'queued task must settle with unavailable on zero capacity');
    const statsA = poolA.getStats();
    assert.equal(statsA.activeWorkers, 0);
    assert.equal(statsA.queuedTasks, 0);
    assert.equal(statsA.unavailable, true);
    assert.equal(poolA.isAvailable(), false);
    assert.equal(hookStarts, 2);
    assert.equal(hookCompletes, 1);
    assert.equal(hookErrors, 1);
    await assert.rejects(
      poolA.fetchAndVerify({ url: 'https://x/4', path: '4', length: 4, expectedHash: '0'.repeat(64) }),
      (err) => err.code === WORKER_POOL_UNAVAILABLE_CODE
    );
  }

  // Zero-worker capacity loss Transition B (end-to-end through createHttpArtifactStorageContext):
  // maxWorkers=2, second spawn() throws -> spawnCapped=true with 1 surviving worker.
  // Later surviving worker fails mid-task while another shard is queued:
  // failed active shard fails closed, queued shard falls back cleanly to main-thread verify,
  // future shards stay on main-thread verify, and all gauges return to 0!
  {
    const capShards = [0, 1, 2, 3].map((i) => makeShard(140 + i, 64));
    const capMap = Object.fromEntries(capShards.map((b, i) => [`c${i}.bin`, b]));
    let spawns = 0;
    let mainFetches = 0;
    let firstWorker = null;
    const origFetchCap = globalThis.fetch;
    globalThis.fetch = async (url) => {
      mainFetches += 1;
      const name = String(url).split('/').pop();
      return { ok: true, status: 206, arrayBuffer: async () => capMap[name].slice().buffer };
    };
    try {
      const ctxCap = createHttpArtifactStorageContext('https://cdn.invalid/cap', {
        modelId: 'ws6a-zero-capacity-b', hashAlgorithm: 'sha256',
        shards: capShards.map((b, i) => ({ filename: `c${i}.bin`, size: 64, hash: sha256Hex(b) })),
      }, {
        verifyHashes: true, retainedVerifiedBytes: 512, retainedReadAhead: false,
        workerMaxCount: 2,
        workerSpawn() {
          spawns += 1;
          if (spawns >= 2) throw new Error('second worker capped');
          const worker = {
            terminated: false, onmessage: null, onerror: null, onmessageerror: null,
            terminate() { this.terminated = true; },
            postMessage(req) {
              queueMicrotask(() => {
                worker.onmessage?.({ data: { id: req.id, event: 'fetch-start' } });
                if (req.path === 'c0.bin') {
                  worker.onmessage?.({ data: { id: req.id, ok: true, status: 206, rawByteLength: 64, byteLength: 64, buffer: capMap['c0.bin'].slice().buffer } });
                } else if (req.path === 'c1.bin') {
                  worker.onerror?.({ message: 'worker crashed mid-flight', preventDefault() {} });
                }
              });
            },
          };
          firstWorker = worker;
          return worker;
        },
      });
      // First read establishes hasCompletedAnyTask=true on worker 0; second concurrent demand caps spawn at 1.
      const p0 = ctxCap.loadShardRange(0, 0, 8);
      const p1 = ctxCap.loadShardRange(1, 0, 8); // triggers spawn #2 -> throws -> spawnCapped=true; queues behind c0!
      const p2 = ctxCap.loadShardRange(2, 0, 8); // queued behind c1!
      assert.deepEqual(new Uint8Array(await p0), capShards[0].slice(0, 8));
      // c1 runs on sole surviving worker -> worker crashes -> c1 fails closed, c2 settles via main-thread fallback!
      const [res1, res2] = await Promise.allSettled([p1, p2]);
      assert.equal(res1.status, 'rejected', 'post-startup failed active shard c1 must fail closed');
      assert.match(String(res1.reason), /worker crashed mid-flight/);
      assert.equal(res2.status, 'fulfilled', 'queued shard c2 must recover via main-thread fallback instead of hanging');
      assert.deepEqual(new Uint8Array(res2.value), capShards[2].slice(0, 8));
      assert.equal(firstWorker.terminated, true);
      // Future shard c3 goes cleanly to main-thread verify without hanging or spawning.
      assert.deepEqual(new Uint8Array(await ctxCap.loadShardRange(3, 0, 8)), capShards[3].slice(0, 8));
      assert.equal(spawns, 2);
      assert.equal(mainFetches, 2);
      const snapCap = ctxCap.getStorageTelemetry();
      assert.equal(snapCap.httpTransport.counters.workerVerifiedRequests, 1);
      assert.equal(snapCap.httpTransport.counters.workerFallbackRequests, 1);
      assert.equal(snapCap.httpTransport.counters.failedRequests, 1);
      assert.equal(snapCap.httpTransport.gauges.pendingRequests, 0);
      assert.equal(snapCap.retained.gauges.inFlightCount, 0);
      ctxCap.releaseRetainedSources();
    } finally {
      globalThis.fetch = origFetchCap;
    }
  }

  // Mixed sizes (40 B, 80 B > half-cap 64 B, 40 B, 40 B, 40 B, 40 B) + >4 callers + jump/backward.
  const sizes = [40, 80, 40, 40, 40, 40];
  const shards = sizes.map((len, i) => makeShard(100 + i, len));
  const shardMap = Object.fromEntries(shards.map((b, i) => [`m${i}.bin`, { bytes: b, status: 206 }]));
  const harness = createMockWorkerHarness(shardMap, { delayMs: 2 });
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    const name = String(url).split('/').pop();
    const bytes = shardMap[name].bytes;
    const match = /^bytes=(\d+)-(\d+)$/.exec(String(init?.headers?.Range || ''));
    const start = match ? Number(match[1]) : 0;
    const end = match ? Number(match[2]) : bytes.length - 1;
    return { ok: true, status: 206, arrayBuffer: async () => bytes.slice(start, end + 1).buffer };
  };
  try {
    const ctx = createHttpArtifactStorageContext('https://cdn.invalid/mixed', {
      modelId: 'ws6a-mixed-sizes-and-jumps', hashAlgorithm: 'sha256',
      shards: shards.map((b, i) => ({ filename: `m${i}.bin`, size: b.length, hash: sha256Hex(b) })),
    }, {
      verifyHashes: true, retainedVerifiedBytes: 128, retainedReadAhead: true,
      workerSpawn: harness.spawn, workerMaxCount: 4,
    });
    // Jump to m2, backward to m0, ineligible m1 (80 > 64), and 5 concurrent callers across shards.
    const results = await Promise.all([
      ctx.loadShardRange(2, 0, 8),
      ctx.loadShardRange(0, 0, 8),
      ctx.loadShardRange(1, 0, 8),
      ctx.loadShardRange(4, 0, 8),
      ctx.loadShardRange(5, 0, 8),
    ]);
    assert.deepEqual(new Uint8Array(results[0]), shards[2].slice(0, 8));
    assert.deepEqual(new Uint8Array(results[1]), shards[0].slice(0, 8));
    assert.deepEqual(new Uint8Array(results[2]), shards[1].slice(0, 8));
    assert.deepEqual(new Uint8Array(results[3]), shards[4].slice(0, 8));
    assert.deepEqual(new Uint8Array(results[4]), shards[5].slice(0, 8));
    // Ineligible 80 B shard m1 must never be sent to retained worker pool.
    assert.equal(harness.messagesSeen.some((m) => m.req.path === 'm1.bin'), false);
    ctx.releaseRetainedSources();
    assert.equal(ctx.getStorageTelemetry().httpTransport.gauges.pendingRequests, 0);
  } finally {
    globalThis.fetch = origFetch;
  }
}

// ---------------------------------------------------------------------------
// 7. WS6b pre-audit matrix: non-worker cap boundaries (128/191/255/256/383/
//    384/640), unsettled FIFO-dropped headroom, sparse text spans, last shard,
//    hc=4 (2 running + 4 queued) promotion & release/close, 6-way CSP fallback,
//    and failed prefetched digest with concurrent waiters.
// ---------------------------------------------------------------------------
{
  const shards = Array.from({ length: 14 }, (_, i) => makeShard(180 + i, 64));
  const stored = Object.fromEntries(shards.map((b, i) => [`n${i}.bin`, b]));

  // 7a. Non-worker path (createArtifactStorageContext, shared across Node file / OPFS / main-thread):
  // 64 B shards under 128/191/255/256/383/384/640 B caps -> 2/2/3/4/5/6/6 total initial reservations!
  for (const [capBytes, expectedReservations] of [
    [128, 2], [191, 2], [255, 3], [256, 4], [383, 5], [384, 6], [640, 6],
  ]) {
    const reads = [];
    const ctx = createArtifactStorageContext({
      manifest: {
        modelId: `ws6b-nonworker-cap-${capBytes}`, hashAlgorithm: 'sha256',
        shards: shards.map((b, i) => ({ filename: `n${i}.bin`, size: 64, hash: sha256Hex(b) })),
      },
      verifyHashes: true, retainedVerifiedBytes: capBytes, retainedReadAhead: true,
      async readRange(p, o, l) { reads.push(p); return stored[p].slice(o, o + l); },
    });
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(0, 0, 8)), shards[0].slice(0, 8));
    assert.equal(reads.length, expectedReservations, `cap=${capBytes} -> ${expectedReservations} initial reservations`);
    const snap = ctx.getStorageTelemetry();
    assert.equal(snap.retained.counters.evictedBeforeDemandShards, 0, `cap=${capBytes} must never prefetch-evict`);
    assert.equal(snap.retained.counters.evictedPartiallyReadShards, 0);
    ctx.releaseRetainedSources();
  }

  // 7b. Non-worker sparse text spans (skip vision/audio), repeated slices on shard 7, last shard,
  // and unsettled FIFO-dropped entry constraining remaining prefetch headroom.
  {
    const sparseReads = [];
    const span = (shard, role) => ({ shard, role });
    const sparseManifest = {
      modelId: 'ws6b-sparse-and-last', hashAlgorithm: 'sha256',
      shards: shards.map((b, i) => ({ filename: `n${i}.bin`, size: 64, hash: sha256Hex(b) })),
      tensors: {
        v0: span(0, 'vision'), t1: span(1, 'matmul'), a2: span(2, 'audio'),
        t3: span(3, 'matmul'), t7: span(7, 'embedding'), a8: span(8, 'audio'),
        t9: span(9, 'matmul'), t10: span(10, 'matmul'), t11: span(11, 'matmul'),
        t12: span(12, 'matmul'), t13: span(13, 'matmul'),
      },
    };
    const ctxSparse = createArtifactStorageContext({
      manifest: sparseManifest, verifyHashes: true, retainedVerifiedBytes: 640, retainedReadAhead: true,
      async readRange(p, o, l) { sparseReads.push(p); return stored[p].slice(o, o + l); },
    });
    // Demand shard 7 twice: skips audio shard 8, prefetches exactly the next 5 text shards [9..13].
    assert.deepEqual(new Uint8Array(await ctxSparse.loadShardRange(7, 0, 8)), shards[7].slice(0, 8));
    assert.deepEqual(new Uint8Array(await ctxSparse.loadShardRange(7, 8, 8)), shards[7].slice(8, 16));
    assert.deepEqual(sparseReads, ['n7.bin', 'n9.bin', 'n10.bin', 'n11.bin', 'n12.bin', 'n13.bin']);
    // Demand last shard (13): hits retained prefetch, issues zero additional prefetches.
    assert.deepEqual(new Uint8Array(await ctxSparse.loadShardRange(13, 0, 8)), shards[13].slice(0, 8));
    assert.equal(sparseReads.length, 6);
    ctxSparse.releaseRetainedSources();

    // Unsettled FIFO-dropped entry reduces prefetch headroom cleanly.
    const gates = new Map();
    const headroomReads = [];
    const ctxHeadroom = createArtifactStorageContext({
      manifest: {
        modelId: 'ws6b-unsettled-fifo-headroom', hashAlgorithm: 'sha256',
        shards: shards.slice(0, 8).map((b, i) => ({ filename: `n${i}.bin`, size: 64, hash: sha256Hex(b) })),
      },
      verifyHashes: true, retainedVerifiedBytes: 192, retainedReadAhead: true,
      async readRange(p, o, l) {
        headroomReads.push(p);
        if (p === 'n0.bin' && !gates.has(p)) await new Promise((r) => gates.set(p, r));
        return stored[p].slice(o, o + l);
      },
    });
    // Hold n0 in flight (n0 + n1 + n2 = 192 B), then demand n3 (FIFO-evicts unsettled n0; droppedInFlightBytes=64!).
    // With n1(64)+n2(64)+n3(64)+dropped(n0=64)=256 > 192, n4 must NOT be prefetched until n0 settles!
    const pN0 = ctxHeadroom.loadShardRange(0, 0, 8);
    assert.deepEqual(new Uint8Array(await ctxHeadroom.loadShardRange(3, 0, 8)), shards[3].slice(0, 8));
    assert.equal(headroomReads.includes('n4.bin'), false, 'unsettled FIFO-dropped n0 must constrain prefetch headroom');
    gates.get('n0.bin')();
    assert.deepEqual(new Uint8Array(await pN0), shards[0].slice(0, 8));
    ctxHeadroom.releaseRetainedSources();
  }

  // 7c. hc=4 (resolved maxWorkers=2) with room for 6 reservations (640 B cap):
  // 2 running on workers + 4 queued, promote queued path n3.bin with repeated demands (1 fetch),
  // let it complete, then verify releaseRetainedSources settles active & queued work cleanly!
  {
    const origNavDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    const held = new Map();
    const postedCounts = new Map();
    const h2 = createMockWorkerHarness({}, {
      async onWorkerMessage(worker, req) {
        postedCounts.set(req.path, (postedCounts.get(req.path) ?? 0) + 1);
        worker.onmessage?.({ data: { id: req.id, event: 'fetch-start' } });
        await new Promise((resolve) => held.set(req.path, { worker, req, resolve }));
        if (worker.terminated) return;
        worker.onmessage?.({ data: { id: req.id, ok: true, status: 206, rawByteLength: 64, byteLength: 64, buffer: stored[req.path].slice().buffer } });
      },
    });
    try {
      Object.defineProperty(globalThis, 'navigator', { configurable: true, writable: true, value: { hardwareConcurrency: 4 } });
      const ctxHc4 = createHttpArtifactStorageContext('https://cdn.invalid/hc4', {
        modelId: 'ws6b-hc4-queue-promote', hashAlgorithm: 'sha256',
        shards: shards.slice(0, 8).map((b, i) => ({ filename: `n${i}.bin`, size: 64, hash: sha256Hex(b) })),
      }, {
        verifyHashes: true, retainedVerifiedBytes: 640, retainedReadAhead: true,
        workerSpawn: h2.spawn, // uses default resolveHttpVerifiedShardWorkerCount() -> 2 for hc=4!
      });
      const p0 = ctxHc4.loadShardRange(0, 0, 8);
      for (let i = 0; i < 20 && held.size < 2; i += 1) await new Promise((r) => setTimeout(r, 2));
      // 6 total admissions (n0..n5), but only 2 posted to workers (hc=4 -> maxWorkers=2) + 4 queued!
      assert.equal(ctxHc4.getStorageTelemetry().retained.gauges.reservedShards, 6);
      assert.equal(ctxHc4.getStorageTelemetry().httpTransport.gauges.workerLimit, 2);
      assert.equal(ctxHc4.getStorageTelemetry().httpTransport.gauges.peakWorkerInFlight, 2);
      assert.equal(held.size, 2, 'only 2 workers active while 4 prefetches remain queued');
      // Promote queued n3.bin with two repeated demands -> still ONE fetch!
      const p3a = ctxHc4.loadShardRange(3, 0, 8);
      const p3b = ctxHc4.loadShardRange(3, 8, 8);
      // Drain n0, n1, n2 so n3 runs and completes, leaving n4/n5 still active/queued.
      for (const name of ['n0.bin', 'n1.bin', 'n2.bin', 'n3.bin']) {
        for (let i = 0; i < 40 && !held.has(name); i += 1) await new Promise((r) => setTimeout(r, 2));
        held.get(name).resolve();
      }
      assert.deepEqual(new Uint8Array(await p0), shards[0].slice(0, 8));
      assert.deepEqual(new Uint8Array(await p3a), shards[3].slice(0, 8));
      assert.deepEqual(new Uint8Array(await p3b), shards[3].slice(8, 16));
      assert.equal(postedCounts.get('n3.bin'), 1, 'promoted queued path must fetch exactly once');
      // Release settles remaining active & queued prefetches synchronously!
      ctxHc4.releaseRetainedSources();
      const relSnap = ctxHc4.getStorageTelemetry();
      assert.equal(relSnap.httpTransport.gauges.pendingRequests, 0);
      assert.equal(relSnap.retained.gauges.inFlightCount, 0);
      assert.equal(relSnap.logicalIo.gauges.pendingOps, 0);
      assert.equal(relSnap.logicalIo.counters.failedVerifyCount, 0);
    } finally {
      if (origNavDesc) Object.defineProperty(globalThis, 'navigator', origNavDesc);
      else delete globalThis.navigator;
    }
  }

  // 7d. 6-way CSP startup fallback (hc=12 -> 6 workers, 6 shards -> 6 main fetches, 0 failedRequests)
  // AND 1 failed prefetched digest with concurrent waiters (all reject, retry verifies cleanly).
  {
    const origNavDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    const origFetch7 = globalThis.fetch;
    let mainFetches = 0;
    globalThis.fetch = async (url) => {
      mainFetches += 1;
      const name = String(url).split('/').pop();
      return { ok: true, status: 206, arrayBuffer: async () => stored[name].slice().buffer };
    };
    try {
      Object.defineProperty(globalThis, 'navigator', { configurable: true, writable: true, value: { hardwareConcurrency: 12 } });
      const csp6Harness = createMockWorkerHarness({}, {
        async onWorkerMessage(worker) {
          await new Promise((r) => setTimeout(r, 2));
          worker.onerror?.({ message: 'CSP blocked 6-way worker', preventDefault() {} });
        },
      });
      const ctxCsp6 = createHttpArtifactStorageContext('https://cdn.invalid/csp6', {
        modelId: 'ws6b-csp-6way', hashAlgorithm: 'sha256',
        shards: shards.slice(0, 6).map((b, i) => ({ filename: `n${i}.bin`, size: 64, hash: sha256Hex(b) })),
      }, {
        verifyHashes: true, retainedVerifiedBytes: 640, retainedReadAhead: true,
        workerSpawn: csp6Harness.spawn,
      });
      const outs = await Promise.all([0, 1, 2, 3, 4, 5].map((i) => ctxCsp6.loadShardRange(i, 0, 8)));
      for (let i = 0; i < 6; i += 1) assert.deepEqual(new Uint8Array(outs[i]), shards[i].slice(0, 8));
      const cspSnap = ctxCsp6.getStorageTelemetry();
      assert.equal(mainFetches, 6);
      assert.equal(cspSnap.httpTransport.gauges.workerLimit, 6);
      assert.equal(cspSnap.httpTransport.counters.requestsIssued, 6);
      assert.equal(cspSnap.httpTransport.counters.failedRequests, 0);
      assert.equal(cspSnap.httpTransport.counters.workerFallbackRequests, 6);
      ctxCsp6.releaseRetainedSources();

      // Failed prefetched digest (n1 tampered while prefetched from n0 demand) with concurrent waiters:
      mainFetches = 0;
      const badN1 = shards[1].slice();
      badN1[7] ^= 1;
      const prefMap = { 'n0.bin': { bytes: shards[0], status: 206 }, 'n1.bin': { bytes: badN1, status: 206 } };
      const prefHarness = createMockWorkerHarness(prefMap, { delayMs: 2 });
      const ctxPrefFail = createHttpArtifactStorageContext('https://cdn.invalid/pref', {
        modelId: 'ws6b-prefetch-digest-fail', hashAlgorithm: 'sha256',
        shards: [0, 1].map((i) => ({ filename: `n${i}.bin`, size: 64, hash: sha256Hex(shards[i]) })),
      }, {
        verifyHashes: true, retainedVerifiedBytes: 256, retainedReadAhead: true,
        workerSpawn: prefHarness.spawn, workerMaxCount: 6,
      });
      assert.deepEqual(new Uint8Array(await ctxPrefFail.loadShardRange(0, 0, 8)), shards[0].slice(0, 8));
      const waiters = await Promise.allSettled([
        ctxPrefFail.loadShardRange(1, 0, 8),
        ctxPrefFail.loadShardRange(1, 8, 8),
        ctxPrefFail.loadShardRange(1, 16, 8),
      ]);
      for (const w of waiters) {
        assert.equal(w.status, 'rejected');
        assert.match(String(w.reason), /hash mismatch/);
      }
      assert.equal(mainFetches, 0, 'failed prefetched digest must fail closed without main-thread fallback');
      prefMap['n1.bin'] = { bytes: shards[1], status: 206 };
      assert.deepEqual(new Uint8Array(await ctxPrefFail.loadShardRange(1, 0, 8)), shards[1].slice(0, 8));
      ctxPrefFail.releaseRetainedSources();
    } finally {
      globalThis.fetch = origFetch7;
      if (origNavDesc) Object.defineProperty(globalThis, 'navigator', origNavDesc);
      else delete globalThis.navigator;
    }
  }
}

console.log('http-verified-shard-worker-pool.test: ok');
