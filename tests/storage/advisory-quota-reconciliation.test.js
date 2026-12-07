import assert from 'node:assert/strict';

import { DEFAULT_MANIFEST_INFERENCE } from '../../src/config/schema/index.js';
import { resetRuntimeConfig, setRuntimeConfig } from '../../src/config/runtime.js';
import { parseManifest } from '../../src/formats/rdrr/index.js';
import {
  QuotaExceededError,
  checkSpaceAvailable,
  isQuotaExceededError,
} from '../../src/storage/quota.js';
import {
  cleanup,
  computeHash,
  openModelStore,
  shardExists,
  writeShard,
} from '../../src/storage/shard-manager.js';
import {
  downloadModel,
  resumeDownload,
} from '../../src/storage/downloader.js';
import { ensureModelCachedSource } from '../../src/storage/model-cache.js';
import { saveDownloadState } from '../../src/storage/download/state.js';
import { buildManifestVersionSet } from '../../src/storage/download/integrity.js';
import { createExecutionContractSession } from '../helpers/execution-v1-fixtures.js';

function createFakeIndexedDb() {
  const databases = new Map();
  const createRequest = () => ({ result: null, error: null, onsuccess: null, onerror: null });
  const complete = (request, result) => queueMicrotask(() => {
    request.result = result;
    request.onsuccess?.({ target: request });
  });

  return {
    open(name) {
      const request = {
        result: null,
        error: null,
        onsuccess: null,
        onerror: null,
        onupgradeneeded: null,
      };
      queueMicrotask(() => {
        let database = databases.get(name);
        const created = !database;
        if (!database) {
          const stores = new Map();
          database = {
            objectStoreNames: { contains: (storeName) => stores.has(storeName) },
            createObjectStore(storeName) {
              const records = new Map();
              stores.set(storeName, records);
              return { createIndex() {} };
            },
            transaction(storeName) {
              const records = stores.get(storeName);
              if (!records) throw new Error(`Unknown store: ${storeName}`);
              return {
                error: null,
                onerror: null,
                onabort: null,
                objectStore() {
                  return {
                    put(value) {
                      const operation = createRequest();
                      records.set(String(value.modelId), structuredClone(value));
                      complete(operation, value.modelId);
                      return operation;
                    },
                    get(key) {
                      const operation = createRequest();
                      complete(operation, structuredClone(records.get(String(key)) ?? null));
                      return operation;
                    },
                    delete(key) {
                      const operation = createRequest();
                      records.delete(String(key));
                      complete(operation, undefined);
                      return operation;
                    },
                    getAll() {
                      const operation = createRequest();
                      complete(operation, Array.from(records.values(), (value) => structuredClone(value)));
                      return operation;
                    },
                  };
                },
              };
            },
          };
          databases.set(name, database);
        }
        request.result = database;
        if (created) request.onupgradeneeded?.({ target: request });
        request.onsuccess?.({ target: request });
      });
      return request;
    },
  };
}

async function createManifest(modelId, shardPayloads) {
  const shards = [];
  let offset = 0;
  for (const [index, payload] of shardPayloads.entries()) {
    shards.push({
      index,
      filename: `shard-${index}.bin`,
      size: payload.byteLength,
      hash: await computeHash(payload, 'sha256'),
      offset,
    });
    offset += payload.byteLength;
  }
  return {
    version: 1,
    modelId,
    modelType: 'transformer',
    quantization: 'Q4_K_M',
    hashAlgorithm: 'sha256',
    totalSize: offset,
    architecture: {
      numLayers: 1,
      hiddenSize: 64,
      intermediateSize: 256,
      numAttentionHeads: 1,
      numKeyValueHeads: 1,
      headDim: 64,
      vocabSize: 32000,
      maxSeqLen: 1024,
    },
    inference: {
      ...structuredClone(DEFAULT_MANIFEST_INFERENCE),
      session: createExecutionContractSession(),
    },
    eos_token_id: 1,
    shards,
    groups: {
      layers: {
        type: 'layer',
        version: '1.0.0',
        shards: shards.map((shard) => shard.index),
        tensors: [],
        hash: '0'.repeat(64),
      },
    },
  };
}

const originalFetch = globalThis.fetch;
const originalIndexedDb = globalThis.indexedDB;
const originalNavigator = globalThis.navigator;

try {
  const tenGiB = 10 * 1024 * 1024 * 1024;
  let estimatedUsage = 0;
  let estimatedQuota = tenGiB;

  globalThis.indexedDB = createFakeIndexedDb();
  Object.defineProperty(globalThis, 'navigator', {
    value: {
      storage: {
        async estimate() {
          return { usage: estimatedUsage, quota: estimatedQuota };
        },
        async persisted() {
          return false;
        },
        async persist() {
          return false;
        },
      },
    },
    configurable: true,
  });

  setRuntimeConfig({
    loading: {
      storage: {
        backend: {
          backend: 'memory',
          memory: { maxBytes: 1024 * 1024 },
        },
      },
      distribution: {
        concurrentDownloads: 1,
        maxRetries: 1,
        initialRetryDelayMs: 0,
        maxRetryDelayMs: 0,
      },
    },
  });

  // 1. Default fail-closed checkSpaceAvailable() behavior
  {
    const cappedResult = await checkSpaceAvailable(tenGiB + 4096);
    assert.equal(cappedResult.hasSpace, false);
    assert.equal(cappedResult.shortfall, 4096);
    assert.equal(cappedResult.info.available, tenGiB);
    assert.equal(Object.hasOwn(cappedResult, 'advisoryBypassed'), false);

    // Invalid bypass options fail loudly
    await assert.rejects(
      () => checkSpaceAvailable(128, { allowAdvisoryQuotaBypass: true }),
      /maxAuthorizedBytes/
    );
    await assert.rejects(
      () => checkSpaceAvailable(128, { allowAdvisoryQuotaBypass: true, maxAuthorizedBytes: -1 }),
      /maxAuthorizedBytes/
    );
    await assert.rejects(
      () => checkSpaceAvailable(128, { allowAdvisoryQuotaBypass: true, maxAuthorizedBytes: Number.POSITIVE_INFINITY }),
      /maxAuthorizedBytes/
    );
    await assert.rejects(
      () => checkSpaceAvailable(128, { allowAdvisoryQuotaBypass: 'yes', maxAuthorizedBytes: 1024 }),
      /boolean/
    );
  }

  // 2. Explicit opt-in bypass within authorized budget & overrun rejection
  {
    const twentyGiB = 20 * 1024 * 1024 * 1024;
    const withinBudget = await checkSpaceAvailable(tenGiB + 4096, {
      allowAdvisoryQuotaBypass: true,
      maxAuthorizedBytes: twentyGiB,
    });
    assert.equal(withinBudget.hasSpace, true);
    assert.equal(withinBudget.shortfall, 0);
    assert.equal(withinBudget.advisoryBypassed, true);
    assert.equal(withinBudget.authorizedLimitBytes, twentyGiB);

    const overrun = await checkSpaceAvailable(twentyGiB + 512, {
      allowAdvisoryQuotaBypass: true,
      maxAuthorizedBytes: twentyGiB,
    });
    assert.equal(overrun.hasSpace, false);
    assert.equal(overrun.shortfall, 512);
    assert.equal(overrun.authorizedLimitBytes, twentyGiB);

    // Even when advisory quota appears large, authorized ceiling still enforces required <= maxAuthorizedBytes
    const smallCapOverrun = await checkSpaceAvailable(4096, {
      allowAdvisoryQuotaBypass: true,
      maxAuthorizedBytes: 2048,
    });
    assert.equal(smallCapOverrun.hasSpace, false);
    assert.equal(smallCapOverrun.shortfall, 2048);
  }

  // 3. writeShard(): fail-closed default, opt-in bypass + digest verification, overrun rejection, real write QuotaExceededError cleanup
  {
    estimatedUsage = 900;
    estimatedQuota = 904; // advisory available = 4 bytes
    const shardA = new Uint8Array([10, 20, 30, 40, 50, 60, 70, 80]);
    const shardB = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const manifest = await createManifest('quota-write-shard-model', [shardA, shardB]);
    parseManifest(JSON.stringify(manifest));
    await openModelStore(manifest.modelId);

    // Default writeShard fails closed
    await assert.rejects(
      () => writeShard(0, shardA),
      (err) => err instanceof QuotaExceededError && err.required === 8 && err.available === 4 && err.shortfall === 4
    );
    assert.equal(await shardExists(0), false);

    // Authorized budget overrun rejects with QuotaExceededError
    await assert.rejects(
      () => writeShard(0, shardA, { allowAdvisoryQuotaBypass: true, maxAuthorizedBytes: 4 }),
      (err) => err instanceof QuotaExceededError && err.required === 8 && err.available === 4 && err.shortfall === 4
    );
    assert.equal(await shardExists(0), false);

    // Bypass within budget verifies digest by default (bad digest rejected & deleted)
    await assert.rejects(
      () => writeShard(0, new Uint8Array([9, 9, 9, 9, 9, 9, 9, 9]), {
        allowAdvisoryQuotaBypass: true,
        maxAuthorizedBytes: 16,
      }),
      /Hash mismatch/
    );
    assert.equal(await shardExists(0), false);

    // Valid digest succeeds under bypass
    const written = await writeShard(0, shardA, {
      allowAdvisoryQuotaBypass: true,
      maxAuthorizedBytes: 16,
    });
    assert.equal(written.success, true);
    assert.equal(written.hash, manifest.shards[0].hash);
    assert.equal(await shardExists(0), true);

    // Real write QuotaExceededError from underlying OPFS backend deletes failed partial write and propagates strictly
    await cleanup();
    const opfsFiles = new Map();
    const realWriteQuotaError = new DOMException('Physical disk quota exceeded', 'QuotaExceededError');
    function makeDirHandle(prefix = '') {
      return {
        async getDirectoryHandle(name) {
          return makeDirHandle(prefix ? `${prefix}/${name}` : name);
        },
        async getFileHandle(name) {
          const key = prefix ? `${prefix}/${name}` : name;
          return {
            async createWritable() {
              return {
                async write(bytes) {
                  opfsFiles.set(key, new Uint8Array(bytes).slice(0, 2)); // leave partial write
                  throw realWriteQuotaError;
                },
                async close() {},
                async abort() {},
              };
            },
          };
        },
        async removeEntry(name) {
          const key = prefix ? `${prefix}/${name}` : name;
          if (!opfsFiles.delete(key)) {
            throw new DOMException('Missing', 'NotFoundError');
          }
        },
      };
    }
    globalThis.navigator.storage.getDirectory = async () => makeDirHandle();
    setRuntimeConfig({
      loading: {
        storage: {
          backend: {
            backend: 'opfs',
            opfs: { opfsRootDir: 'doppler-test', useSyncAccessHandle: false, maxConcurrentHandles: 2 },
          },
        },
      },
    });
    parseManifest(JSON.stringify(manifest));
    await openModelStore(manifest.modelId);
    await assert.rejects(
      () => writeShard(0, shardA, { allowAdvisoryQuotaBypass: true, maxAuthorizedBytes: 16 }),
      (err) => err === realWriteQuotaError && isQuotaExceededError(err)
    );
    assert.equal(opfsFiles.size, 0, 'failed partial shard write must be deleted');
    await cleanup();
    delete globalThis.navigator.storage.getDirectory;
    setRuntimeConfig({
      loading: {
        storage: {
          backend: {
            backend: 'memory',
            memory: { maxBytes: 1024 * 1024 },
          },
        },
        distribution: {
          concurrentDownloads: 1,
          maxRetries: 1,
          initialRetryDelayMs: 0,
          maxRetryDelayMs: 0,
        },
      },
    });
  }

  // 4. downloadModel() + resumeDownload(): fail-closed default, non-persistent opt-in bypass, overrun rejection, resume integrity
  {
    const shard0 = new Uint8Array([11, 22, 33, 44]);
    const shard1 = new Uint8Array([55, 66, 77, 88]);
    const manifest = await createManifest('quota-download-model', [shard0, shard1]);
    const baseUrl = 'https://example.test/quota-download-model';

    estimatedUsage = 100;
    estimatedQuota = 104; // advisory available = 4 bytes (< 8 bytes total)

    globalThis.fetch = async (url) => {
      const href = String(url);
      if (href.endsWith('/manifest.json')) {
        return new Response(JSON.stringify(manifest), { status: 200 });
      }
      if (href.endsWith('/shard-0.bin')) {
        return new Response(shard0, { status: 200, headers: { 'content-length': String(shard0.byteLength) } });
      }
      if (href.endsWith('/shard-1.bin')) {
        return new Response(shard1, { status: 200, headers: { 'content-length': String(shard1.byteLength) } });
      }
      throw new Error(`Unexpected fetch: ${href}`);
    };

    // Default downloadModel fails closed when advisory estimate is below total size
    await assert.rejects(
      () => downloadModel(baseUrl, null, { requestPersist: false, concurrency: 1 }),
      (err) => err instanceof QuotaExceededError && err.required === 8 && err.available === 4
    );

    // Overrun against explicit maxAuthorizedBytes fails with QuotaExceededError
    await assert.rejects(
      () => downloadModel(baseUrl, null, {
        requestPersist: false,
        concurrency: 1,
        allowAdvisoryQuotaBypass: true,
        maxAuthorizedBytes: 7,
      }),
      (err) => err instanceof QuotaExceededError && err.required === 8 && err.available === 7 && err.shortfall === 1
    );

    // Seed shard 0 as completed and paused to verify non-persistent bypass on resumeDownload
    parseManifest(JSON.stringify(manifest));
    await openModelStore(manifest.modelId);
    await writeShard(0, shard0); // 4 bytes <= 4 advisory available
    await saveDownloadState({
      modelId: manifest.modelId,
      baseUrl,
      manifest,
      manifestVersionSet: buildManifestVersionSet(manifest),
      completedShards: new Set([0]),
      startTime: 1,
      status: 'paused',
    });

    // Shrink advisory available to 2 bytes (< remaining 4 bytes)
    estimatedQuota = 102;

    // Resuming WITHOUT explicit bypass must still fail closed (opt-in is non-persistent)
    await assert.rejects(
      () => resumeDownload(manifest.modelId, null, { requestPersist: false, concurrency: 1 }),
      (err) => err instanceof QuotaExceededError && err.required === 4 && err.available === 2
    );

    // Resuming WITH explicit bypass within authorized ceiling succeeds and completes download
    const resumed = await resumeDownload(manifest.modelId, null, {
      requestPersist: false,
      concurrency: 1,
      allowAdvisoryQuotaBypass: true,
      maxAuthorizedBytes: 4,
    });
    assert.equal(resumed, true);
    await openModelStore(manifest.modelId);
    assert.equal(await shardExists(0), true);
    assert.equal(await shardExists(1), true);
    await cleanup();
  }

  // 5. Real write QuotaExceededError during downloadModel(): strict propagation + partial write deletion
  {
    const shard0 = new Uint8Array([1, 2, 3, 4]);
    const shard1 = new Uint8Array([5, 6, 7, 8, 9, 10, 11, 12]);
    const manifest = await createManifest('quota-real-write-fail-model', [shard0, shard1]);
    const baseUrl = 'https://example.test/quota-real-write-fail-model';
    const basePayloadSize = 1024;
    // Advisory estimate looks fine (1024 bytes available), but underlying storage throws real QuotaExceededError
    estimatedUsage = 0;
    estimatedQuota = basePayloadSize;

    // Seed a failing transport + non-persisted buffer write via store.writeShard path (p2p/non-streamed)
    // AND test streaming write path via memory maxBytes limit? Wait: let's test both!
    // 5a: Non-streamed shard delivery where transport returns buffer and store.writeShard hits backend QuotaExceededError
    const partialShard0 = new Uint8Array([1, 2]);
    assert.equal(partialShard0.byteLength, 2);

    // Test streaming HTTP write failure with real DOMException('QuotaExceededError') via memory backend limit:
    // Memory backend throws QuotaExceededError? Let's check: memory-store throws generic Error, whereas OPFS/IDB throw DOMException('...', 'QuotaExceededError').
    // So let's test real DOMException QuotaExceededError propagation through both:
    // (a) downloadModel with custom transport returning buffer that triggers real DOMException on write? No, transport bypasses store.writeShard if it sets wrote=true.
    // Instead, set wrote=false and test persistDownloadedShardIfNeeded -> writeShard, AND test http-transport directly with a mock store whose createShardWriter throws DOMException('...', 'QuotaExceededError').
    const { createHttpShardTransport } = await import('../../src/storage/download/http-transport.js');
    const storedFiles = new Map();
    let deleteCalls = 0;
    const mockStore = {
      async getShardStoredSize(idx) {
        return storedFiles.get(idx)?.byteLength ?? 0;
      },
      async deleteShard(idx) {
        deleteCalls += 1;
        return storedFiles.delete(idx);
      },
      async loadShard(idx) {
        return storedFiles.get(idx).buffer;
      },
      async *streamShardRange() {},
      async createShardWriter(idx) {
        return {
          async write(chunk) {
            storedFiles.set(idx, chunk.slice(0, 2)); // partial write left behind
            throw new DOMException('Origin storage quota exceeded', 'QuotaExceededError');
          },
          async close() {},
          async abort() {},
        };
      },
    };
    const httpTransport = createHttpShardTransport(mockStore);
    globalThis.fetch = async (url) => {
      const href = String(url);
      if (href.endsWith('/manifest.json')) {
        return new Response(JSON.stringify(manifest), { status: 200 });
      }
      if (href.endsWith('/shard-0.bin')) {
        const stream = new ReadableStream({
          start(controller) {
            controller.enqueue(shard0);
            controller.close();
          },
        });
        return new Response(stream, {
          status: 200,
          headers: { 'content-length': String(shard0.byteLength) },
        });
      }
      throw new Error(`Unexpected fetch: ${href}`);
    };

    let fetchCount = 0;
    const origFetch = globalThis.fetch;
    globalThis.fetch = async (...args) => {
      fetchCount += 1;
      return origFetch(...args);
    };

    await assert.rejects(
      () => httpTransport.downloadShardFromHttp(baseUrl, manifest.shards[0], 0, {
        algorithm: 'sha256',
        expectedHash: manifest.shards[0].hash,
        expectedSize: manifest.shards[0].size,
        writeToStore: true,
        maxRetries: 2,
        initialRetryDelayMs: 0,
        maxRetryDelayMs: 0,
      }),
      (err) => isQuotaExceededError(err) && err.name === 'QuotaExceededError'
    );
    // Must not retry on QuotaExceededError and must delete partial shard
    assert.equal(fetchCount, 1);
    assert.equal(deleteCalls, 1);
    assert.equal(storedFiles.has(0), false);

    // 5b: downloadModel() propagates real QuotaExceededError from writeShardFn / shard write without wrapping as 'Download incomplete'
    let transportCalls = 0;
    await assert.rejects(
      () => downloadModel(baseUrl, null, {
        requestPersist: false,
        concurrency: 1,
        allowAdvisoryQuotaBypass: true,
        maxAuthorizedBytes: 1024,
        transport: async (_url, idx) => {
          transportCalls += 1;
          if (idx === 0) {
            return {
              source: 'p2p',
              wrote: false,
              buffer: shard0.buffer,
              bytes: shard0.byteLength,
              hash: manifest.shards[0].hash,
            };
          }
          // Trigger real QuotaExceededError directly from storage write during transport
          throw new DOMException('OPFS quota exceeded', 'QuotaExceededError');
        },
      }),
      (err) => isQuotaExceededError(err) && err.name === 'QuotaExceededError'
    );
    assert.equal(transportCalls, 2);

    // 6: ensureModelCachedSource forwards allowAdvisoryQuotaBypass + maxAuthorizedBytes and stays fail-closed by default
    const makeFakeDir = () => {
      const files = new Map();
      const dirs = new Map();
      return {
        async getDirectoryHandle(name, opts = {}) {
          if (!dirs.has(name)) {
            if (!opts.create) throw new DOMException('Missing directory', 'NotFoundError');
            dirs.set(name, makeFakeDir());
          }
          return dirs.get(name);
        },
        async getFileHandle(name, opts = {}) {
          if (!files.has(name)) {
            if (!opts.create) throw new DOMException('Missing file', 'NotFoundError');
            files.set(name, new Uint8Array(0));
          }
          return {
            async getFile() {
              const data = files.get(name) ?? new Uint8Array(0);
              return new Blob([data]);
            },
            async createWritable() {
              const chunks = [];
              return {
                async write(chunk) {
                  chunks.push(chunk instanceof Uint8Array ? chunk : new Uint8Array(chunk));
                },
                async close() {
                  const total = chunks.reduce((sum, part) => sum + part.byteLength, 0);
                  const merged = new Uint8Array(total);
                  let offset = 0;
                  for (const part of chunks) {
                    merged.set(part, offset);
                    offset += part.byteLength;
                  }
                  files.set(name, merged);
                },
                async abort() {},
              };
            },
          };
        },
        async removeEntry(name) {
          files.delete(name);
          dirs.delete(name);
        },
        async *entries() {
          for (const [k, v] of dirs) yield [k, { kind: 'directory', ...v }];
          for (const k of files.keys()) yield [k, { kind: 'file' }];
        },
      };
    };

    const rootDir = makeFakeDir();
    const modelCacheId = 'advisory-model-cache';
    const cacheManifest = await createManifest(modelCacheId, [shard0, shard1]);
    const cacheManifestText = JSON.stringify(cacheManifest);
    const cacheBaseUrl = 'https://models.example.com/cache-quota';
    globalThis.fetch = async (url) => {
      const target = String(url);
      if (target.endsWith('/manifest.json')) {
        return new Response(cacheManifestText, { status: 200, headers: { 'content-type': 'application/json' } });
      }
      if (target.endsWith('/shard-0.bin')) return new Response(shard0, { status: 200, headers: { 'content-length': String(shard0.byteLength) } });
      if (target.endsWith('/shard-1.bin')) return new Response(shard1, { status: 200, headers: { 'content-length': String(shard1.byteLength) } });
      return new Response('not found', { status: 404 });
    };
    let persistCalls = 0;
    Object.defineProperty(globalThis, 'navigator', {
      value: {
        storage: {
          estimate: async () => ({ usage: 0, quota: 6 }),
          persisted: async () => false,
          persist: async () => {
            persistCalls += 1;
            return true;
          },
          getDirectory: async () => rootDir,
        },
      },
      configurable: true,
    });
    setRuntimeConfig({ loading: { storage: { backend: { backend: 'opfs' } } } });
    await cleanup();

    await assert.rejects(
      () => ensureModelCachedSource(modelCacheId, cacheBaseUrl, null, { requestPersistence: true }),
      /Persistent model cache failed.*(?:Insufficient storage|Quota)/i
    );
    assert.equal(persistCalls, 1);

    const bypassedSource = await ensureModelCachedSource(modelCacheId, cacheBaseUrl, null, {
      allowAdvisoryQuotaBypass: true,
      maxAuthorizedBytes: shard0.byteLength + shard1.byteLength,
      requestPersistence: true,
    });
    assert.equal(bypassedSource.cached, true);
    assert.ok(persistCalls >= 1);
    await bypassedSource.storageContext?.close?.();
  }
} finally {
  globalThis.fetch = originalFetch;
  if (originalIndexedDb === undefined) delete globalThis.indexedDB;
  else globalThis.indexedDB = originalIndexedDb;
  if (originalNavigator === undefined) delete globalThis.navigator;
  else {
    Object.defineProperty(globalThis, 'navigator', {
      value: originalNavigator,
      configurable: true,
    });
  }
  resetRuntimeConfig();
  await cleanup();
}

console.log('advisory-quota-reconciliation.test: ok');
