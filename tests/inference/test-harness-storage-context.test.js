import assert from 'node:assert/strict';
import os from 'node:os';
import path from 'node:path';
import fs from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { getRuntimeConfig, setRuntimeConfig, snapshotRuntimeConfig } from '../../src/config/runtime.js';
import { setDevice } from '../../src/gpu/device.js';
import { registerPipeline } from '../../src/inference/pipelines/registry.js';
import { createExecutionContractSession } from '../helpers/execution-v1-fixtures.js';

import {
  createHarnessShardStorageContext,
  initializeInference,
} from '../../src/tooling/test-harness.js';

const manifest = {
  modelId: 'test-harness-storage-context',
  version: 1,
  hashAlgorithm: 'blake3',
  shards: [
    {
      filename: 'shard_00000.bin',
      size: 4,
      hash: '',
    },
  ],
};

{
  // The fixture shard carries no digest, so this block opts out of verification
  // explicitly; the default policy would (correctly) refuse to read it.
  const originalConfig = snapshotRuntimeConfig(getRuntimeConfig());
  setRuntimeConfig({ loading: { shardCache: { verifyHashes: false } } });
  const tempRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'doppler-harness-storage-'));
  try {
    await fs.writeFile(path.join(tempRoot, 'shard_00000.bin'), new Uint8Array([1, 2, 3, 4]));
    const storageContext = createHarnessShardStorageContext(pathToFileURL(tempRoot).href, manifest);
    assert.equal(storageContext.verifyHashes, false);
    assert.equal(typeof storageContext.loadShard, 'function');
    assert.equal(typeof storageContext.loadShardRange, 'function');
    assert.equal(typeof storageContext.streamShardRange, 'function');
    const slice = new Uint8Array(await storageContext.loadShardRange(0, 1, 2));
    assert.deepEqual(Array.from(slice), [2, 3]);
  } finally {
    await fs.rm(tempRoot, { recursive: true, force: true });
    setRuntimeConfig(originalConfig);
  }
}

{
  // Under the default policy the same unhashed fixture is refused.
  const tempRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'doppler-harness-storage-verify-'));
  try {
    await fs.writeFile(path.join(tempRoot, 'shard_00000.bin'), new Uint8Array([1, 2, 3, 4]));
    const storageContext = createHarnessShardStorageContext(pathToFileURL(tempRoot).href, manifest);
    assert.equal(storageContext.verifyHashes, true);
    await assert.rejects(() => storageContext.loadShardRange(0, 1, 2), /missing a hash digest/);
  } finally {
    await fs.rm(tempRoot, { recursive: true, force: true });
  }
}

{
  const storageContext = createHarnessShardStorageContext('https://example.com/model', manifest);
  assert.equal(typeof storageContext.loadShard, 'function');
  assert.equal(storageContext.loadShardRange, undefined);
  assert.equal(storageContext.streamShardRange, undefined);
}

{
  const storageContext = createHarnessShardStorageContext(
    'https://example.com/model',
    manifest,
    null,
    { loadMode: 'http' }
  );
  assert.equal(typeof storageContext.loadShard, 'function');
  assert.equal(typeof storageContext.loadShardRange, 'function');
  assert.equal(typeof storageContext.streamShardRange, 'function');
}

// The shared HTTP harness consumes both verificationBufferBytes and retainedVerifiedBytes.
{
  const originalConfig = snapshotRuntimeConfig(getRuntimeConfig());
  const originalFetch = globalThis.fetch;
  const bytes = Uint8Array.from({ length: 4 * 1024 * 1024 + 73 }, (_, index) => index % 251);
  const hash = createHash('sha256').update(bytes).digest('hex');
  const httpManifest = {
    modelId: 'harness-buffered-verification', hashAlgorithm: 'sha256', shards: [
      { filename: 'weights.bin', size: bytes.length, hash },
    ],
  };
  let stored = bytes;
  const ranges = [];
  try {
    globalThis.fetch = async (_url, options) => {
      const [, startText, endText] = /^bytes=(\d+)-(\d+)$/.exec(options.headers.Range);
      const start = Number(startText), end = Number(endText);
      ranges.push([start, end]);
      return { ok: true, status: 206, arrayBuffer: async () => stored.slice(start, end + 1).buffer };
    };

    // With retention disabled, buffered verification still checks once and then fetches the range.
    setRuntimeConfig({
      loading: { shardCache: { verifyHashes: true, verificationBufferBytes: bytes.length, retainedVerifiedBytes: 0 } },
    });
    const bufferedOnly = createHarnessShardStorageContext('https://example.com/model', httpManifest, null, { loadMode: 'http' });
    assert.deepEqual(new Uint8Array(await bufferedOnly.loadShardRange(0, 5, 3)), bytes.slice(5, 8));
    assert.deepEqual(ranges, [[0, bytes.length - 1], [5, 7]]);

    // With retainedVerifiedBytes active, verified bytes serve multiple ranges in one fetch until released.
    ranges.length = 0;
    setRuntimeConfig({
      loading: { shardCache: { verifyHashes: true, verificationBufferBytes: bytes.length, retainedVerifiedBytes: bytes.length * 2 } },
    });
    const retained = createHarnessShardStorageContext('https://example.com/model', httpManifest, null, { loadMode: 'http' });
    assert.deepEqual(new Uint8Array(await retained.loadShardRange(0, 5, 3)), bytes.slice(5, 8));
    assert.deepEqual(new Uint8Array(await retained.loadShardRange(0, 10, 4)), bytes.slice(10, 14));
    assert.deepEqual(ranges, [[0, bytes.length - 1]], 'retained verified shard serves ranges without re-downloading');
    retained.releaseRetainedSources();
    assert.deepEqual(new Uint8Array(await retained.loadShardRange(0, 10, 4)), bytes.slice(10, 14));
    assert.deepEqual(ranges, [[0, bytes.length - 1], [10, 13]]);

    // 1-bit tamper fails closed even with retention enabled.
    stored = bytes.slice();
    stored[1024] ^= 1;
    const tampered = createHarnessShardStorageContext('https://example.com/model', httpManifest, null, { loadMode: 'http' });
    await assert.rejects(() => tampered.loadShardRange(0, 5, 3), /hash mismatch/);
  } finally {
    globalThis.fetch = originalFetch;
    setRuntimeConfig(originalConfig);
  }
}

// Node file harness contexts forward retainedVerifiedBytes and fail closed on 1-bit tamper.
{
  const originalConfig = snapshotRuntimeConfig(getRuntimeConfig());
  const tempRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'doppler-harness-node-retained-'));
  const shardFile = path.join(tempRoot, 'shard_00000.bin');
  const bytes = Uint8Array.from({ length: 64 }, (_, index) => (index * 3 + 1) & 255);
  const hashedManifest = {
    modelId: 'harness-node-retained',
    version: 1,
    hashAlgorithm: 'sha256',
    shards: [{ filename: 'shard_00000.bin', size: bytes.length, hash: createHash('sha256').update(bytes).digest('hex') }],
  };
  let storageContext = null;
  try {
    setRuntimeConfig({ loading: { shardCache: { verifyHashes: true, retainedVerifiedBytes: 1024 } } });
    const tampered = bytes.slice();
    tampered[9] ^= 1;
    await fs.writeFile(shardFile, tampered);
    const badContext = createHarnessShardStorageContext(pathToFileURL(tempRoot).href, hashedManifest);
    await assert.rejects(() => badContext.loadShardRange(0, 0, 8), /hash mismatch/);
    await badContext.close?.();

    await fs.writeFile(shardFile, bytes);
    storageContext = createHarnessShardStorageContext(pathToFileURL(tempRoot).href, hashedManifest);
    assert.deepEqual(new Uint8Array(await storageContext.loadShardRange(0, 0, 8)), bytes.slice(0, 8));
    await fs.unlink(shardFile);
    assert.deepEqual(new Uint8Array(await storageContext.loadShardRange(0, 8, 8)), bytes.slice(8, 16));
    storageContext.releaseRetainedSources();
    await storageContext.close?.();
    await assert.rejects(() => storageContext.loadShardRange(0, 16, 8), { code: 'ENOENT' });
  } finally {
    await storageContext?.close?.();
    await fs.rm(tempRoot, { recursive: true, force: true });
    setRuntimeConfig(originalConfig);
  }
}

// initializeInference starts read-ahead before createPipeline and always releases retained
// sources in finally on both success and failure.
{
  const originalConfig = snapshotRuntimeConfig(getRuntimeConfig());
  const originalFetch = globalThis.fetch;
  const fakeDevice = {
    createBuffer() { return {}; },
    createBindGroup() { return {}; },
    createCommandEncoder() { return {}; },
    createShaderModule() { return {}; },
    queue: { submit() {} },
    features: new Set(),
    limits: {},
  };
  const shard0 = Uint8Array.from({ length: 64 }, (_, index) => (index + 11) & 255);
  const shard1 = Uint8Array.from({ length: 64 }, (_, index) => (index + 77) & 255);
  const testManifest = {
    modelId: 'harness-lifecycle-retention',
    modelType: 'harness-retention-test',
    version: 1,
    quantization: 'F16',
    eos_token_id: 1,
    hashAlgorithm: 'sha256',
    architecture: {
      numLayers: 1,
      hiddenSize: 16,
      intermediateSize: 32,
      numAttentionHeads: 1,
      numKeyValueHeads: 1,
      headDim: 16,
      vocabSize: 32,
      maxSeqLen: 64,
    },
    inference: {
      attention: {
        queryPreAttnScalar: 16,
        attnLogitSoftcapping: null,
        slidingWindow: null,
        queryKeyNorm: false,
        valueNorm: false,
        attentionBias: false,
        causal: true,
      },
      normalization: {
        rmsNormEps: 1e-6,
        rmsNormWeightOffset: false,
        postAttentionNorm: false,
        preFeedforwardNorm: false,
        postFeedforwardNorm: false,
      },
      ffn: {
        activation: 'silu',
        gatedActivation: true,
        branchMode: 'auto',
        useDoubleWideMlp: false,
        swigluLimit: null,
      },
      rope: {
        ropeTheta: 10000,
        ropeLocalTheta: null,
        ropeScalingType: null,
        ropeScalingFactor: 1.0,
        mropeInterleaved: false,
        mropeSection: null,
        partialRotaryFactor: null,
        ropeLocalPartialRotaryFactor: null,
        ropeFrequencyBaseDim: null,
        ropeLocalFrequencyBaseDim: null,
        ropeLocalScalingType: null,
        ropeLocalScalingFactor: 1.0,
        yarnBetaFast: null,
        yarnBetaSlow: null,
        yarnOriginalMaxPos: null,
        longropeShortFactor: null,
        longropeLongFactor: null,
        longropeOriginalMaxPos: null,
        ropeLocalYarnBetaFast: null,
        ropeLocalYarnBetaSlow: null,
        ropeLocalYarnOriginalMaxPos: null,
      },
      output: {
        finalLogitSoftcapping: null,
        tieWordEmbeddings: true,
        scaleEmbeddings: false,
        embeddingScale: null,
        logitInputScale: 1.0,
        embeddingPostprocessor: null,
        embeddingTranspose: false,
        embeddingVocabSize: 32,
      },
      layerPattern: {
        type: 'all_global',
        globalPattern: null,
        period: null,
        offset: null,
        residualBranchScale: 1.0,
      },
      chatTemplate: {
        type: null,
        enabled: false,
      },
      session: createExecutionContractSession(),
    },
    tensorsFile: 'tensors.json',
    totalSize: shard0.length + shard1.length,
    shards: [
      { index: 0, filename: 'shard_00000.bin', size: shard0.length, offset: 0, hash: createHash('sha256').update(shard0).digest('hex') },
      { index: 1, filename: 'shard_00001.bin', size: shard1.length, offset: shard0.length, hash: createHash('sha256').update(shard1).digest('hex') },
    ],
  };
  const manifestText = JSON.stringify(testManifest);
  const shardsByFile = { 'shard_00000.bin': shard0, 'shard_00001.bin': shard1 };
  let fetchEvents = [];
  let shouldFailCreatePipeline = false;
  let capturedStorage = null;
  registerPipeline('harness-retention-test', async (_manifest, contexts) => {
    capturedStorage = contexts.storage;
    // Demand-driven lookahead does not blindly prefetch shard 0 before first demand.
    assert.equal(
      fetchEvents.filter((event) => event.file === 'shard_00000.bin').length,
      0,
      'startReadAhead must not blindly seed shard 0 before demand'
    );
    assert.deepEqual(new Uint8Array(await contexts.storage.loadShardRange(0, 4, 8)), shard0.slice(4, 12));
    assert.deepEqual(new Uint8Array(await contexts.storage.loadShardRange(0, 12, 8)), shard0.slice(12, 20));
    const shard0Fetches = fetchEvents.filter((event) => event.file === 'shard_00000.bin');
    assert.equal(shard0Fetches.length, 1, 'retained shard 0 serves createPipeline reads in one fetch');
    assert.ok(
      fetchEvents.some((event) => event.file === 'shard_00001.bin' && event.start === 0 && event.end === 63),
      'demanding shard 0 must issue non-evicting lookahead for shard 1'
    );
    if (shouldFailCreatePipeline) {
      throw new Error('simulated createPipeline failure');
    }
    return { resolvedKernelPath: null };
  });
  try {
    setDevice(fakeDevice, { platformConfig: null });
    setRuntimeConfig({
      loading: { shardCache: { verifyHashes: true, retainedVerifiedBytes: 256, verificationBufferBytes: 256 } },
    });
    globalThis.fetch = async (url, init = {}) => {
      const target = String(url);
      if (target.endsWith('/manifest.json')) {
        return { ok: true, status: 200, text: async () => manifestText };
      }
      const file = target.split('/').pop();
      const bytes = shardsByFile[file];
      const match = /^bytes=(\d+)-(\d+)$/.exec(String(init?.headers?.Range ?? ''));
      const start = match ? Number(match[1]) : 0;
      const end = match ? Number(match[2]) : bytes.length - 1;
      fetchEvents.push({ file, start, end });
      return { ok: true, status: 206, arrayBuffer: async () => bytes.slice(start, end + 1).buffer };
    };

    // Success path: retained sources are released after createPipeline completes.
    fetchEvents = [];
    shouldFailCreatePipeline = false;
    await initializeInference('https://example.com/model', { loadMode: 'http', log: () => {} });
    const countAfterSuccess = fetchEvents.length;
    assert.deepEqual(new Uint8Array(await capturedStorage.loadShardRange(0, 32, 4)), shard0.slice(32, 36));
    assert.deepEqual(
      fetchEvents.slice(countAfterSuccess),
      [{ file: 'shard_00000.bin', start: 32, end: 35 }],
      'releaseRetainedSources runs after createPipeline succeeds'
    );

    // Failure path: retained sources are still released in finally when createPipeline rejects.
    fetchEvents = [];
    shouldFailCreatePipeline = true;
    await assert.rejects(
      () => initializeInference('https://example.com/model', { loadMode: 'http', log: () => {} }),
      /simulated createPipeline failure/
    );
    const countAfterFailure = fetchEvents.length;
    assert.deepEqual(new Uint8Array(await capturedStorage.loadShardRange(0, 40, 4)), shard0.slice(40, 44));
    assert.deepEqual(
      fetchEvents.slice(countAfterFailure),
      [{ file: 'shard_00000.bin', start: 40, end: 43 }],
      'releaseRetainedSources runs in finally when createPipeline throws'
    );
  } finally {
    setDevice(null, { platformConfig: null });
    globalThis.fetch = originalFetch;
    setRuntimeConfig(originalConfig);
  }
}

console.log('test-harness-storage-context.test: ok');
