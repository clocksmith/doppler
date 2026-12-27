import assert from 'node:assert/strict';

import { DEFAULT_KVCACHE_CONFIG, DEFAULT_MANIFEST_INFERENCE } from '../../src/config/schema/index.js';
import { resetRuntimeConfig, setRuntimeConfig } from '../../src/config/runtime.js';
import {
  cleanup,
  computeSHA256,
  deleteFileFromStore,
  openModelStore,
  saveAuxFile,
  modelExists,
} from '../../src/storage/shard-manager.js';
import { loadPersistentModelSource } from '../../src/storage/model-cache.js';
import { ensureModelCachedSource } from '../../src/tooling/opfs-cache.js';

const originalFetch = globalThis.fetch;
const originalNavigator = globalThis.navigator;

function clone(value) {
  return structuredClone(value);
}

function toBytes(value) {
  if (value instanceof Uint8Array) return value;
  if (value instanceof ArrayBuffer) return new Uint8Array(value);
  if (typeof value === 'string') return new TextEncoder().encode(value);
  return new Uint8Array(0);
}

function createFileHandle(initialBytes = new Uint8Array(0)) {
  let bytes = initialBytes.slice(0);
  return {
    async getFile() {
      return {
        size: bytes.byteLength,
        async text() {
          return new TextDecoder().decode(bytes);
        },
        async arrayBuffer() {
          return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
        },
        slice(start, end) {
          const sliced = bytes.slice(start, end);
          return {
            async arrayBuffer() {
              return sliced.buffer.slice(sliced.byteOffset, sliced.byteOffset + sliced.byteLength);
            },
          };
        },
      };
    },
    async createWritable() {
      let working = bytes.slice(0);
      return {
        async write(value) {
          if (value && typeof value === 'object' && value.type === 'write') {
            const payload = toBytes(value.data);
            const position = Number.isFinite(value.position) ? Math.max(0, Math.floor(value.position)) : 0;
            const next = new Uint8Array(Math.max(working.byteLength, position + payload.byteLength));
            next.set(working);
            next.set(payload, position);
            working = next;
            return;
          }
          working = toBytes(value).slice(0);
        },
        async close() {
          bytes = working;
        },
        async abort() {},
      };
    },
  };
}

function createDirectoryHandle() {
  const directories = new Map();
  const files = new Map();
  return {
    async getDirectoryHandle(name, options = {}) {
      if (!directories.has(name)) {
        if (options.create !== true) {
          const error = new Error(`Directory not found: ${name}`);
          error.name = 'NotFoundError';
          throw error;
        }
        directories.set(name, createDirectoryHandle());
      }
      return directories.get(name);
    },
    async getFileHandle(name, options = {}) {
      if (!files.has(name)) {
        if (options.create !== true) {
          const error = new Error(`File not found: ${name}`);
          error.name = 'NotFoundError';
          throw error;
        }
        files.set(name, createFileHandle());
      }
      return files.get(name);
    },
    async removeEntry(name) {
      if (files.delete(name) || directories.delete(name)) return;
      const error = new Error(`Entry not found: ${name}`);
      error.name = 'NotFoundError';
      throw error;
    },
    async *entries() {
      for (const [name, handle] of directories) yield [name, { kind: 'directory', ...handle }];
      for (const [name, handle] of files) yield [name, { kind: 'file', ...handle }];
    },
  };
}

async function createManifest(modelId, shardBytes) {
  return {
    version: 1,
    modelId,
    modelType: 'transformer',
    quantization: 'Q4_K_M',
    hashAlgorithm: 'sha256',
    totalSize: shardBytes.byteLength,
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
      ...clone(DEFAULT_MANIFEST_INFERENCE),
      session: {
        compute: {
          defaults: {
            activationDtype: 'f16',
            mathDtype: 'f16',
            accumDtype: 'f32',
            outputDtype: 'f16',
          },
        },
        kvcache: {
          ...clone(DEFAULT_KVCACHE_CONFIG),
          layout: 'contiguous',
          kvDtype: 'f16',
          tiering: { ...clone(DEFAULT_KVCACHE_CONFIG).tiering, mode: 'off' },
          quantization: { ...clone(DEFAULT_KVCACHE_CONFIG).quantization },
        },
        decodeLoop: {
          batchSize: 4,
          stopCheckMode: 'batch',
          readbackInterval: 1,
          ringTokens: 1,
          ringStop: 1,
          ringStaging: 1,
          disableCommandBatching: false,
        },
      },
    },
    eos_token_id: 1,
    shards: [{
      index: 0,
      filename: 'model-00001-of-00001.bin',
      size: shardBytes.byteLength,
      hash: await computeSHA256(shardBytes),
      offset: 0,
    }],
    groups: {
      layers: {
        type: 'layer',
        version: '1.0.0',
        shards: [0],
        tensors: [],
        hash: '0'.repeat(64),
      },
    },
  };
}

try {
  const root = createDirectoryHandle();
  Object.defineProperty(globalThis, 'navigator', {
    value: {
      storage: {
        async getDirectory() {
          return root;
        },
        async estimate() {
          return { usage: 0, quota: 1024 * 1024 };
        },
        async persisted() {
          return true;
        },
      },
    },
    configurable: true,
  });
  setRuntimeConfig({
    loading: {
      storage: {
        backend: {
          backend: 'opfs',
          opfs: {
            useSyncAccessHandle: false,
            maxConcurrentHandles: 2,
          },
        },
      },
    },
  });

  const modelId = 'opfs-cached-source-contract';
  const modelBaseUrl = 'https://weights.example.test/pinned/opfs-cached-source-contract';
  const manifestUrl = 'https://metadata.example.test/migrated/manifest.json';
  const shardBytes = new Uint8Array([7, 11, 13, 17]);
  const manifest = await createManifest(modelId, shardBytes);
  const manifestText = JSON.stringify(manifest);
  const expectedManifestHash = await computeSHA256(new TextEncoder().encode(manifestText));
  let fetchCount = 0;
  globalThis.fetch = async (url) => {
    fetchCount += 1;
    const href = String(url);
    if (href === manifestUrl) {
      return new Response(manifestText, { status: 200 });
    }
    if (href === `${modelBaseUrl}/model-00001-of-00001.bin`) {
      return new Response(shardBytes, { status: 200 });
    }
    throw new Error(`Unexpected fetch: ${href}`);
  };

  await assert.rejects(
    () => ensureModelCachedSource(modelId, modelBaseUrl, null, { manifestUrl }),
    /manifestUrl requires expectedManifestHash/
  );
  assert.equal(fetchCount, 0);
  await assert.rejects(
    () => ensureModelCachedSource(modelId, modelBaseUrl, null, {
      manifestUrl, expectedManifestHash: 'f'.repeat(64),
    }),
    /manifest hash mismatch/
  );
  assert.equal(fetchCount, 1, 'mismatched metadata must not fetch shards');
  assert.equal(await modelExists(modelId), false, 'mismatched metadata must not open a store');

  const imported = await ensureModelCachedSource(modelId, modelBaseUrl, null, {
    expectedManifestHash,
    manifestUrl,
  });
  assert.equal(imported.cacheState, 'imported');
  assert.equal(imported.storageBackend, 'opfs');
  assert.equal(imported.totalBytes, shardBytes.byteLength);
  assert.equal(imported.manifestText, manifestText);
  assert.equal(imported.manifestHash, expectedManifestHash);
  assert.deepEqual(new Uint8Array(await imported.storageContext.loadShard(0)), shardBytes);
  await imported.storageContext.close();
  assert.ok(fetchCount >= 2);

  globalThis.fetch = async () => {
    throw new Error('warm pinned cache must not use the network');
  };
  const hitEvents = [];
  const hit = await ensureModelCachedSource(modelId, modelBaseUrl, (event) => hitEvents.push(event), {
    expectedManifestHash,
    manifestUrl,
  });
  assert.equal(hit.cacheState, 'verified-hit');
  assert.equal(hit.fromCache, true);
  assert.equal(hit.manifestText, manifestText);
  assert.equal(hit.manifestHash, expectedManifestHash);
  assert.deepEqual(new Uint8Array(await hit.storageContext.loadShardRange(0, 1, 2)), shardBytes.slice(1, 3));
  assert.ok(hitEvents.some((event) => event.stage === 'cache-queued'));
  assert.ok(hitEvents.some((event) => (
    event.stage === 'cache-start' && Number.isFinite(event.queueWaitMs)
  )));
  assert.ok(hitEvents.some((event) => event.stage === 'cache-hit'));
  await hit.storageContext.close();

  const persistentEvents = [];
  const persistent = await loadPersistentModelSource(
    modelId,
    (event) => persistentEvents.push(event)
  );
  assert.equal(persistent.cacheState, 'verified-hit');
  assert.equal(persistent.fromCache, true);
  assert.equal(persistent.manifestHash, expectedManifestHash);
  assert.ok(persistentEvents.some((event) => event.stage === 'cache-queued'));
  assert.ok(persistentEvents.some((event) => event.stage === 'cache-start'));
  await persistent.storageContext.close();

  // Checking on read refuses the same damaged bytes as the full check, at the first read of the shard.
  const onRead = await loadPersistentModelSource(modelId, null, null, { verifyOnRead: true, retainedVerifiedBytes: 1024 });
  assert.equal(onRead.storageContext.verifyHashes, true);
  assert.equal(onRead.storageContext.hashesTrusted, false);
  assert.deepEqual(new Uint8Array(await onRead.storageContext.loadShardRange(0, 1, 2)), shardBytes.slice(1, 3));
  await onRead.storageContext.close();
  await openModelStore(modelId);
  await saveAuxFile('model-00001-of-00001.bin', Uint8Array.from(shardBytes, (value, index) => (index === 3 ? value ^ 1 : value)));
  assert.equal(await loadPersistentModelSource(modelId), null);
  const damaged = await loadPersistentModelSource(modelId, null, null, { verifyOnRead: true, retainedVerifiedBytes: 1024 });
  await assert.rejects(damaged.storageContext.loadShardRange(0, 0, 2), /hash mismatch/);
  await damaged.storageContext.close();

  await openModelStore(modelId);
  await deleteFileFromStore('model-00001-of-00001.bin');
  let repairFetches = 0;
  globalThis.fetch = async (url) => {
    repairFetches += 1;
    const href = String(url);
    if (href === manifestUrl) return new Response(manifestText, { status: 200 });
    if (href === `${modelBaseUrl}/model-00001-of-00001.bin`) return new Response(shardBytes, { status: 200 });
    throw new Error(`Unexpected repair fetch: ${href}`);
  };
  const repaired = await ensureModelCachedSource(modelId, modelBaseUrl, null, {
    expectedManifestHash,
    manifestUrl,
  });
  assert.equal(repaired.cacheState, 'imported');
  assert.ok(repairFetches >= 2);
  await repaired.storageContext.close();

  await assert.rejects(
    () => ensureModelCachedSource(modelId, modelBaseUrl, null, {
      expectedManifestHash: 'f'.repeat(64),
      manifestUrl,
    }),
    /manifest hash mismatch/
  );
  const preserved = await loadPersistentModelSource(modelId);
  assert.equal(preserved.manifestHash, expectedManifestHash, 'refused metadata must preserve the old complete cache');
  await preserved.storageContext.close();
  const interruptedId = `${modelId}-interrupted`;
  const interruptedManifest = await createManifest(interruptedId, shardBytes);
  const interruptedText = JSON.stringify(interruptedManifest);
  const interruptedHash = await computeSHA256(new TextEncoder().encode(interruptedText));
  const controller = new AbortController();
  globalThis.fetch = async (url) => {
    if (String(url) === manifestUrl) return new Response(interruptedText);
    assert.equal(String(url), `${modelBaseUrl}/model-00001-of-00001.bin`);
    controller.abort();
    return new Response(shardBytes);
  };
  await assert.rejects(
    () => ensureModelCachedSource(interruptedId, modelBaseUrl, null, {
      manifestUrl, expectedManifestHash: interruptedHash, signal: controller.signal,
    }),
    (error) => error?.name === 'AbortError'
  );
  assert.equal(await loadPersistentModelSource(interruptedId), null,
    'cancelled partial download must not become a loadable source');

  // A refreshed cache entry is stored in the spelling that releases before the window field refuse.
  const windowedId = `${modelId}-windowed`;
  const windowed = await createManifest(windowedId, shardBytes);
  windowed.inference.attention.slidingWindow = 8;
  let served = JSON.stringify({ ...windowed, metadata: { ...windowed.metadata, sourceRuntime: { note: 'kept' } } });
  globalThis.fetch = async (url) => new Response(String(url).endsWith('manifest.json') ? served : shardBytes);
  await (await ensureModelCachedSource(windowedId, modelBaseUrl)).storageContext.close();
  served = JSON.stringify(windowed);
  const refreshed = await ensureModelCachedSource(windowedId, modelBaseUrl);
  await refreshed.storageContext.close();
  const stored = JSON.parse(refreshed.manifestText);
  assert.deepEqual(stored.metadata.sourceRuntime, { note: 'kept' }, 'the refresh must have kept the cached metadata');
  assert.deepEqual(stored.inference.attention.window, { size: 8, sides: 'past' });
  assert.equal(stored.inference.attention.slidingWindow, undefined);
} finally {
  globalThis.fetch = originalFetch;
  if (originalNavigator === undefined) {
    delete globalThis.navigator;
  } else {
    Object.defineProperty(globalThis, 'navigator', {
      value: originalNavigator,
      configurable: true,
    });
  }
  resetRuntimeConfig();
  await cleanup();
}

console.log('opfs-cached-source-contract.test: ok');
