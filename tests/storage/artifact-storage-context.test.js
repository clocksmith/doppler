import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, unlinkSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { tmpdir } from 'node:os';
import { createHash } from 'node:crypto';
import { createNodeFileAccess } from '../../src/storage/node-file-access.js';
import { createArtifactRangeLoaders, createRetainedSources } from '../../src/storage/artifact-range-loaders.js';
import { ShardCache } from '../../src/loader/shard-cache.js';
import { _assembleShardDataToGpuBuffer } from '../../src/loader/model-executor.js';
import { setDevice } from '../../src/gpu/device.js';
import { destroyBufferPool } from '../../src/memory/buffer-pool.js';

import {
  ARTIFACT_FORMAT_DIRECT_SOURCE,
  ARTIFACT_FORMAT_RDRR,
  createArtifactStorageContext,
  createHttpArtifactStorageContext,
  createNodeFileArtifactStorageContext,
  getArtifactFormat,
} from '../../src/storage/artifact-storage-context.js';
import {
  createPipelineLoadTiming,
  finalizePipelineStorageTelemetry,
  recordPipelineStorageCheckpoint,
} from '../../src/inference/pipelines/text/loading/pipeline-load-timing.js';
import {
  DEFAULT_SHARD_CACHE_CONFIG,
  resolveShardRetainedReadAhead,
} from '../../src/config/schema/runtime/loading.schema.js';
import { getRuntimeConfig, resetRuntimeConfig, setRuntimeConfig } from '../../src/config/runtime.js';
import { createHarnessShardStorageContext } from '../../src/tooling/test-harness.js';

// Whole-file consumers receive the exact bytes that passed verification, in
// one read. Each full read remains verified even when its source later changes.
{
  const original = Uint8Array.from({ length: 73 }, (_, index) => index);
  let stored = original;
  const calls = [];
  const context = createArtifactStorageContext({
    manifest: { modelId: 'full-shard-verification', hashAlgorithm: 'sha256', shards: [
      { filename: 'weights.bin', size: original.length,
        hash: createHash('sha256').update(original).digest('hex') },
    ] },
    verifyHashes: true,
    async readRange(path, offset, length) {
      calls.push({ path, offset, length });
      return stored.slice(offset, offset + length);
    },
    async *streamRange() { throw new Error('Full reads must not stream a second copy'); },
  });
  assert.deepEqual(new Uint8Array(await context.loadShard(0)), original);
  assert.deepEqual(calls, [{ path: 'weights.bin', offset: 0, length: original.length }]);
  stored = original.slice();
  stored[5] ^= 1;
  await assert.rejects(context.loadShard(0), /Artifact shard hash mismatch/);
  stored = original.subarray(0, original.length - 1);
  await assert.rejects(context.loadShard(0), /Artifact shard short read for verification/);
  stored = original;
  assert.deepEqual(new Uint8Array(await context.loadShard(0)), original);
}

// Partial consumers continue to verify incrementally before returning ranges.
{
  const bytes = Uint8Array.of(1, 2, 3, 4);
  let stored = Uint8Array.of(1, 2, 3, 9), calls = 0, short = false;
  const context = createArtifactStorageContext({
    manifest: { modelId: 'range-into', hashAlgorithm: 'sha256', shards: [
      { filename: 'weights.bin', size: 4, hash: createHash('sha256').update(bytes).digest('hex') }
    ] }, verifyHashes: true,
    async readRange(_path, offset, length) { return stored.slice(offset, offset + length); },
    async readInto(name, offset, destination) {
      calls++; assert.equal(name, 'weights.bin');
      destination.set(stored.subarray(offset, offset + destination.length));
      return short ? destination.length - 1 : destination.length;
    }
  });
  const destination = new Uint8Array(2);
  await assert.rejects(context.loadShardRangeInto(0, 1, destination), /hash mismatch/);
  assert.equal(calls, 0, 'Range-into never bypasses whole-source verification');
  assert.deepEqual([...destination], [0, 0]);
  stored = bytes;
  assert.equal(await context.loadShardRangeInto(0, 1, destination), 2);
  assert.deepEqual([...destination], [2, 3]);
  await assert.rejects(context.loadShardRangeInto(0, 3, destination), /exceeds/);
  short = true;
  await assert.rejects(context.loadShardRangeInto(0, 0, destination), /short read/);
}

for (const verificationBufferBytes of [undefined, 0, 72]) {
  const bytes = Uint8Array.from({ length: 73 }, (_, index) => index);
  let streamed = 0;
  const context = createArtifactStorageContext({
    manifest: { modelId: 'range-shard-verification', hashAlgorithm: 'sha256', shards: [
      { filename: 'weights.bin', size: bytes.length,
        hash: createHash('sha256').update(bytes).digest('hex') },
    ] },
    verifyHashes: true,
    verificationBufferBytes,
    async readRange(_path, offset, length) { return bytes.slice(offset, offset + length); },
    async *streamRange() {
      streamed++;
      yield bytes.subarray(0, 32);
      yield bytes.subarray(32);
    },
  });
  assert.deepEqual(new Uint8Array(await context.loadShardRange(0, 5, 3)), bytes.slice(5, 8));
  assert.deepEqual(new Uint8Array(await context.loadShardRange(0, 8, 3)), bytes.slice(8, 11));
  assert.equal(streamed, 1, 'Verified ranges share one bounded verification task');
}

// The optional whole-source verification workspace is shared across concurrent
// range consumers, and a failed verification does not block another source.
{
  const bytes = Uint8Array.from({ length: 73 }, (_, index) => index);
  const hash = createHash('sha256').update(bytes).digest('hex');
  const manifest = { modelId: 'buffered-range-verification', hashAlgorithm: 'sha256', shards: [
    { filename: 'first.bin', size: bytes.length, hash },
    { filename: 'second.bin', size: bytes.length, hash },
  ] };
  let active = 0, maximumActive = 0, failures = 1, fullReads = 0;
  const options = {
    manifest, verifyHashes: true, verificationBufferBytes: bytes.length,
    async readRange(path, offset, length) {
      if (length === bytes.length) {
        fullReads++;
        active++;
        maximumActive = Math.max(maximumActive, active);
        await Promise.resolve();
        active--;
        if (path === 'first.bin' && failures-- > 0) return bytes.subarray(0, bytes.length - 1);
      }
      return bytes.slice(offset, offset + length);
    },
    async *streamRange() { throw new Error('The admitted buffer must be verified as a whole'); },
  };
  const context = createArtifactStorageContext(options);
  const results = await Promise.allSettled([
    context.loadShardRange(0, 5, 3), context.loadShardRange(1, 8, 3),
  ]);
  assert.equal(results[0].status, 'rejected');
  assert.match(String(results[0].reason), /short read/);
  assert.equal(results[1].status, 'fulfilled');
  assert.deepEqual(new Uint8Array(results[1].value), bytes.slice(8, 11));
  assert.deepEqual(new Uint8Array(await context.loadShardRange(0, 5, 3)), bytes.slice(5, 8));
  assert.deepEqual(new Uint8Array(await context.loadShardRange(0, 8, 3)), bytes.slice(8, 11));
  assert.equal(fullReads, 3, 'Failed source retries; successful verification is reused');
  assert.equal(maximumActive, 1);
  for (const value of [-1, 1.5, NaN, null, Number.MAX_SAFE_INTEGER + 1]) {
    assert.throws(() => createArtifactStorageContext({ ...options, verificationBufferBytes: value }), /non-negative safe integer/);
  }
}

// Retained verified shards: every shard is downloaded once, checked before any byte is
// handed out, and freed once it has been read in full or the loader releases it.
{
  const shard = (seed) => Uint8Array.from({ length: 64 }, (_, index) => (index * 7 + seed) & 255);
  const stored = Object.fromEntries([0, 1, 2, 3].map((index) => [`shard-${index}.bin`, shard(index)]));
  const manifest = { modelId: 'retained-shards', hashAlgorithm: 'sha256', shards: Object.entries(stored).map(([filename, bytes]) => (
    { filename, size: bytes.length, hash: createHash('sha256').update(bytes).digest('hex') })) };
  const reads = [];
  const open = (extra = {}) => createArtifactStorageContext({
    manifest, verifyHashes: true, retainedVerifiedBytes: 128,
    async readRange(path, offset, length) {
      reads.push([path, offset, length]);
      return stored[path].slice(offset, offset + length);
    },
    ...extra,
  });
  const context = open();
  for (let index = 0; index < 4; index++) {
    const source = stored[`shard-${index}.bin`];
    assert.deepEqual(new Uint8Array(await context.loadShardRange(index, 3, 13)), source.slice(3, 16));
    const streamed = [];
    for await (const chunk of context.streamShardRange(index, 16, 48, { chunkBytes: 20 })) streamed.push(...chunk);
    assert.deepEqual(streamed, [...source.slice(16)]);
  }
  assert.deepEqual(reads, [0, 1, 2, 3].map((index) => [`shard-${index}.bin`, 0, 64]), 'one whole download per shard');

  // A released shard was already verified, so a later range reads only what it needs.
  reads.length = 0;
  context.releaseRetainedSources();
  assert.deepEqual(new Uint8Array(await context.loadShardRange(1, 8, 4)), stored['shard-1.bin'].slice(8, 12));
  assert.deepEqual(reads, [['shard-1.bin', 8, 4]]);

  // Closing, as a failed load does, frees the kept bytes and keeps no more, with or without a source to close.
  for (const extra of [{}, { close: async () => { reads.push('closed'); } }]) {
    const failed = open(extra);
    await failed.loadShardRange(0, 0, 8);
    reads.length = 0;
    await failed.close();
    await failed.loadShardRange(0, 8, 8);
    await failed.loadShardRange(3, 0, 8);
    await failed.loadShardRange(3, 8, 8);
    assert.deepEqual(reads.slice(-1), [['shard-3.bin', 8, 8]], 'nothing is served from kept bytes after close');
    assert.equal(reads.includes('closed'), Boolean(extra.close));
  }

  // The caller owns the bytes it gets: changing them must not change a later read.
  const owned = open();
  new Uint8Array(await owned.loadShardRange(0, 0, 8)).fill(0);
  assert.deepEqual(new Uint8Array(await owned.loadShardRange(0, 0, 8)), stored['shard-0.bin'].slice(0, 8));

  // Changed bytes are refused on both paths, and a corrected source can be read again.
  const good = stored['shard-2.bin'];
  stored['shard-2.bin'] = Uint8Array.from(good, (value, index) => (index === 40 ? value ^ 1 : value));
  const damaged = open();
  await assert.rejects(damaged.loadShardRange(2, 0, 4), /hash mismatch/);
  await assert.rejects((async () => { for await (const _ of damaged.streamShardRange(2, 0, 4)); })(), /hash mismatch/);
  stored['shard-2.bin'] = good;
  assert.deepEqual(new Uint8Array(await damaged.loadShardRange(2, 0, 4)), good.slice(0, 4));

  // Reading ahead defaults to true (demand-driven, no blind shard-0 seed) and skips shards that hold only vision or audio tensors.
  const span = (shard, role) => ({ shard, role });
  const mixed = { ...manifest, tensors: { image: span(0, 'vision'), first: { role: 'embedding', spans: [{ shardIndex: 1 }] },
    sound: span(2, 'audio'), last: span(3, 'matmul') } };
  reads.length = 0;
  const ahead = open({ manifest: mixed, streamRange: async function* () { throw new Error('kept bytes must serve streamed reads'); } });
  ahead.startReadAhead();
  assert.deepEqual(reads, [], 'startReadAhead does not blindly prefetch shard 0 before demand');
  for await (const chunk of ahead.streamShardRange(1, 0, 64, { chunkBytes: 64 })) assert.deepEqual(chunk, stored['shard-1.bin']);
  assert.deepEqual(reads, [['shard-1.bin', 0, 64], ['shard-3.bin', 0, 64]], 'demand on shard 1 skips audio shard 2 and prefetches shard 3');
  assert.deepEqual(new Uint8Array(await ahead.loadShardRange(3, 0, 64)), stored['shard-3.bin']);
  assert.deepEqual(reads, [['shard-1.bin', 0, 64], ['shard-3.bin', 0, 64]]);
  const closed = open({ manifest: mixed });
  await closed.close();
  reads.length = 0;
  closed.startReadAhead();
  assert.deepEqual(reads, [], 'a closed context starts no read');

  // Shards over half the budget keep the incremental check and are never retained.
  reads.length = 0;
  const tight = open({ retainedVerifiedBytes: 100 });
  assert.deepEqual(new Uint8Array(await tight.loadShardRange(0, 1, 2)), stored['shard-0.bin'].slice(1, 3));
  assert.deepEqual(reads, [['shard-0.bin', 0, 64], ['shard-0.bin', 1, 2]]);

  // loadShardRangeInto reuses retained verified bytes, respects subview boundaries,
  // isolates caller mutations, fails closed on 1-bit tamper, and falls back after release.
  {
    const rangeReads = [];
    let readIntoCalls = 0;
    const retainedInto = open({
      retainedVerifiedBytes: 256,
      async readRange(path, offset, length) {
        rangeReads.push([path, offset, length]);
        return stored[path].slice(offset, offset + length);
      },
      async readInto(path, offset, destination) {
        readIntoCalls++;
        destination.set(stored[path].subarray(offset, offset + destination.byteLength));
        return destination.byteLength;
      },
    });
    const backing = new Uint8Array(24).fill(0xee);
    const subview = backing.subarray(2, 18);
    assert.equal(await retainedInto.loadShardRangeInto(0, 4, subview), 16);
    assert.equal(readIntoCalls, 0, 'retained verified bytes serve loadShardRangeInto without readInto');
    assert.deepEqual(subview, stored['shard-0.bin'].slice(4, 20));
    assert(backing.subarray(0, 2).every((b) => b === 0xee));
    assert(backing.subarray(18).every((b) => b === 0xee));
    subview.fill(0);
    const second = new Uint8Array(16);
    assert.equal(await retainedInto.loadShardRangeInto(0, 4, second), 16);
    assert.deepEqual(second, stored['shard-0.bin'].slice(4, 20));
    assert.equal(readIntoCalls, 0);
    retainedInto.releaseRetainedSources();
    const afterRelease = new Uint8Array(8);
    assert.equal(await retainedInto.loadShardRangeInto(0, 20, afterRelease), 8);
    assert.equal(readIntoCalls, 1, 'after release, loadShardRangeInto falls back to readInto');
    assert.deepEqual(afterRelease, stored['shard-0.bin'].slice(20, 28));

    const originalShard0 = stored['shard-0.bin'];
    stored['shard-0.bin'] = Uint8Array.from(originalShard0, (value, index) => (index === 40 ? value ^ 1 : value));
    let tamperedReadIntoCalls = 0;
    const tamperedInto = open({
      retainedVerifiedBytes: 256,
      async readInto() {
        tamperedReadIntoCalls++;
        throw new Error('tampered shard must never invoke readInto');
      },
    });
    const untouched = new Uint8Array(4).fill(0xaa);
    await assert.rejects(tamperedInto.loadShardRangeInto(0, 0, untouched), /hash mismatch/);
    assert.equal(tamperedReadIntoCalls, 0);
    assert.deepEqual([...untouched], [0xaa, 0xaa, 0xaa, 0xaa]);
    stored['shard-0.bin'] = originalShard0;
    assert.equal(await tamperedInto.loadShardRangeInto(0, 0, untouched), 4);
    assert.deepEqual(untouched, originalShard0.slice(0, 4));
  }
}

// Outside verificationBufferBytes (0 or below shard size), browser verification must stay
// strictly incremental instead of buffering whole shards in WebCrypto; at or above the shard
// size, buffered verification serializes WebCrypto hashing with peak concurrency 1.
{
  const first = Uint8Array.from({ length: 73 }, (_, index) => (index * 13 + 5) & 255);
  const second = Uint8Array.from({ length: 73 }, (_, index) => (index * 17 + 9) & 255);
  const manifest = {
    modelId: 'streaming-verification-budget-bounds',
    hashAlgorithm: 'sha256',
    shards: [
      { filename: 'first.bin', size: first.length, hash: createHash('sha256').update(first).digest('hex') },
      { filename: 'second.bin', size: second.length, hash: createHash('sha256').update(second).digest('hex') },
    ],
  };
  const hostProcess = globalThis.process;
  const subtle = globalThis.crypto?.subtle;
  const originalDigest = subtle?.digest;
  let digestCalls = [];
  let activeDigests = 0;
  let peakDigests = 0;
  if (subtle && typeof originalDigest === 'function') {
    subtle.digest = async function patchedDigest(algorithm, data) {
      activeDigests++;
      peakDigests = Math.max(peakDigests, activeDigests);
      digestCalls.push({ algorithm, byteLength: data.byteLength });
      try {
        await Promise.resolve();
        return await originalDigest.call(this, algorithm, data);
      } finally {
        activeDigests--;
      }
    };
  }
  try {
    globalThis.process = undefined;
    for (const verificationBufferBytes of [0, 72, 73]) {
      digestCalls = [];
      activeDigests = 0;
      peakDigests = 0;
      let stored = { 'first.bin': first, 'second.bin': second };
      const makeContext = () => createArtifactStorageContext({
        manifest,
        verifyHashes: true,
        verificationBufferBytes,
        retainedVerifiedBytes: 0,
        async readRange(sourcePath, offset, length) {
          return stored[sourcePath].slice(offset, offset + length);
        },
        async *streamRange(sourcePath) {
          const bytes = stored[sourcePath];
          yield bytes.subarray(0, 32);
          yield bytes.subarray(32);
        },
      });
      const okContext = makeContext();
      const [outA, outB] = await Promise.all([
        okContext.loadShardRange(0, 10, 6),
        okContext.loadShardRange(1, 10, 6),
      ]);
      assert.deepEqual(new Uint8Array(outA), first.slice(10, 16));
      assert.deepEqual(new Uint8Array(outB), second.slice(10, 16));
      if (subtle && typeof originalDigest === 'function') {
        if (verificationBufferBytes < first.length) {
          assert.equal(digestCalls.length, 0, `budget ${verificationBufferBytes} must stay incremental`);
        } else {
          assert.deepEqual(digestCalls, [
            { algorithm: 'SHA-256', byteLength: first.length },
            { algorithm: 'SHA-256', byteLength: second.length },
          ]);
          assert.equal(peakDigests, 1, 'admitted buffered WebCrypto verification must serialize');
        }
      }
      stored = {
        'first.bin': Uint8Array.from(first, (value, index) => (index === 17 ? value ^ 1 : value)),
        'second.bin': second,
      };
      const badContext = makeContext();
      await assert.rejects(badContext.loadShardRange(0, 10, 6), /hash mismatch/);
    }
  } finally {
    globalThis.process = hostProcess;
    if (subtle && typeof originalDigest === 'function') {
      subtle.digest = originalDigest;
    }
  }
}

// Independent official BLAKE3 digest, plus the retained pre-correction digest
// for identical bytes. Verification must reject the latter without mutation.
{
  const vectors = JSON.parse(readFileSync(new URL('./blake3-vectors.json', import.meta.url), 'utf8'));
  const standard = vectors.cases.find(row => row.length === 65).hex;
  const legacy = 'b5ef4905c6aa739c7c0573dc76813e0b6ef2da83aafbc212bb4e30181783671f';
  const bytes = Uint8Array.from({ length: 65 }, (_, index) => index);
  for (const streaming of [false, true]) {
    for (const digest of [standard, legacy]) {
      const manifest = { modelId: 'blake3-control', hashAlgorithm: 'blake3', shards: [
        { filename: 'weights.bin', size: bytes.length, hash: digest },
      ] };
      const original = JSON.stringify(manifest);
      const context = createArtifactStorageContext({
        manifest, verifyHashes: true,
        async readRange(_path, offset, length) { return bytes.slice(offset, offset + length); },
        streamRange: streaming ? async function* () {
          yield bytes.subarray(0, 64);
          yield bytes.subarray(64);
        } : undefined,
      });
      if (digest === standard) {
        assert.deepEqual(new Uint8Array(await context.loadShard(0)), bytes);
      } else {
        await assert.rejects(context.loadShard(0), /Artifact shard hash mismatch/);
        await assert.rejects(context.loadShard(0), /Artifact shard hash mismatch/);
      }
      assert.equal(JSON.stringify(manifest), original, 'verification must not rewrite legacy identity');
      assert.deepEqual([...bytes], Array.from({ length: 65 }, (_, index) => index));
    }
  }
}

{
  const directSourceManifest = {
    modelId: 'direct-source-format-test',
    shards: [{ filename: 'source_00000.bin', size: 16 }],
    metadata: {
      sourceRuntime: {
        mode: 'direct-source',
        sourceKind: 'safetensors',
      },
    },
  };
  assert.equal(getArtifactFormat(directSourceManifest), ARTIFACT_FORMAT_DIRECT_SOURCE);
  assert.throws(() => createArtifactStorageContext({
    manifest: directSourceManifest, verificationBufferBytes: 16,
    async readRange() { throw new Error('Unsupported policy must fail before reading'); },
  }), /supported only for RDRR/);
}

{
  const rdrrManifest = {
    modelId: 'rdrr-format-test',
    shards: [{ filename: 'shard_00000.bin', size: 16 }],
  };
  assert.equal(getArtifactFormat(rdrrManifest), ARTIFACT_FORMAT_RDRR);
}

{
  const storedRdrrManifest = {
    modelId: 'stored-rdrr-format-test',
    shards: [{ filename: 'shard_00000.bin', size: 16 }],
    metadata: {
      sourceRuntime: {
        mode: 'direct-source',
        sourceKind: 'rdrr',
      },
    },
  };
  assert.equal(getArtifactFormat(storedRdrrManifest), ARTIFACT_FORMAT_RDRR);
}

{
  assert.equal(getArtifactFormat({ modelId: 'invalid-format-test' }), null);
}

{
  const fixtureDir = mkdtempSync(path.join(tmpdir(), 'doppler-artifact-storage-context-'));
  const shardPath = path.join(fixtureDir, 'source_00000.bin');
  const manifest = {
    modelId: 'artifact-node-file-reader-cache-test',
    shards: [{ filename: 'source_00000.bin', size: 32 }],
  };
  writeFileSync(shardPath, Uint8Array.from({ length: 32 }, (_, index) => index));
  let storageContext = null;
  try {
    // The fixture carries no digests; this case covers range reads, so verification is off explicitly.
    storageContext = createNodeFileArtifactStorageContext(fixtureDir, manifest, { verifyHashes: false });
    assert.equal(storageContext.verifyHashes, false);
    assert.ok(storageContext, 'node file artifact storage context should be created for filesystem manifests');
    assert.equal(typeof storageContext.close, 'function');
    const firstRange = await storageContext.loadShardRange(0, 0, 8);
    const secondRange = await storageContext.loadShardRange(0, 8, 8);
    assert.equal(new Uint8Array(firstRange).byteLength, 8);
    assert.equal(new Uint8Array(secondRange).byteLength, 8);
    await storageContext.close?.();
  } finally {
    await storageContext?.close?.();
    rmSync(fixtureDir, { recursive: true, force: true });
  }
}

// Node file artifact storage forwards retainedVerifiedBytes and fails closed on disk tamper.
{
  const fixtureDir = mkdtempSync(path.join(tmpdir(), 'doppler-node-retained-'));
  const shardPath = path.join(fixtureDir, 'shard_00000.bin');
  const validBytes = Uint8Array.from({ length: 32 }, (_, index) => index + 1);
  const manifest = {
    modelId: 'node-file-retained-verified-test',
    hashAlgorithm: 'sha256',
    shards: [{
      filename: 'shard_00000.bin',
      size: validBytes.length,
      hash: createHash('sha256').update(validBytes).digest('hex'),
    }],
  };
  let badContext = null;
  let okContext = null;
  try {
    const tamperedBytes = validBytes.slice();
    tamperedBytes[7] ^= 1;
    writeFileSync(shardPath, tamperedBytes);
    badContext = createNodeFileArtifactStorageContext(fixtureDir, manifest, {
      verifyHashes: true,
      retainedVerifiedBytes: 1024,
    });
    await assert.rejects(badContext.loadShardRange(0, 0, 8), /hash mismatch/);

    writeFileSync(shardPath, validBytes);
    okContext = createNodeFileArtifactStorageContext(fixtureDir, manifest, {
      verifyHashes: true,
      retainedVerifiedBytes: 1024,
    });
    assert.deepEqual(new Uint8Array(await okContext.loadShardRange(0, 0, 8)), validBytes.slice(0, 8));
    // Close open handle and remove the backing file: the next range must come from retained verified bytes.
    unlinkSync(shardPath);
    assert.deepEqual(new Uint8Array(await okContext.loadShardRange(0, 8, 8)), validBytes.slice(8, 16));
    okContext.releaseRetainedSources();
    await okContext.close?.();
    await assert.rejects(okContext.loadShardRange(0, 16, 8), { code: 'ENOENT' });
  } finally {
    await badContext?.close?.();
    await okContext?.close?.();
    rmSync(fixtureDir, { recursive: true, force: true });
  }
}

{
  const calls = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url: String(url), init });
    return {
      ok: true,
      status: 200,
      arrayBuffer: async () => Uint8Array.from([9, 8]).buffer,
      text: async () => '{"ok":true}',
    };
  };
  try {
    const manifest = {
      modelId: 'artifact-http-no-store-test',
      hashAlgorithm: 'blake3',
      tensorsFile: 'tensors.json',
      shards: [{ filename: 'shard_00000.bin', size: 4, hash: null }],
    };
    const storageContext = createHttpArtifactStorageContext('https://example.com/model', manifest, {
      verifyHashes: false,
    });
    const bytes = new Uint8Array(await storageContext.loadShardRange(0, 1, 2));
    assert.deepEqual(Array.from(bytes), [9, 8]);
    assert.equal(await storageContext.loadTensorsJson(), '{"ok":true}');
    assert.equal(calls[0].url, 'https://example.com/model/shard_00000.bin');
    assert.equal(calls[0].init.cache, 'no-store');
    assert.equal(calls[0].init.headers.Range, 'bytes=1-2');
    assert.equal(calls[1].url, 'https://example.com/model/tensors.json');
    assert.equal(calls[1].init.cache, 'no-store');
  } finally {
    globalThis.fetch = originalFetch;
  }
}

{
  // HTTP contexts verify by default; a manifest without digests cannot be read
  // until the caller disables verification explicitly.
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => ({
    ok: true,
    status: 200,
    arrayBuffer: async () => Uint8Array.from([1, 2, 3, 4]).buffer,
    text: async () => '{}',
  });
  try {
    const manifest = {
      modelId: 'artifact-http-default-verify-test',
      hashAlgorithm: 'blake3',
      shards: [{ filename: 'shard_00000.bin', size: 4, hash: null }],
    };
    const storageContext = createHttpArtifactStorageContext('https://example.com/model', manifest);
    assert.equal(storageContext.verifyHashes, true, 'http contexts verify by default');
    await assert.rejects(() => storageContext.loadShardRange(0, 1, 2), /missing a hash digest/);
    await assert.rejects(() => storageContext.loadShard(0), /missing a hash digest/);
  } finally {
    globalThis.fetch = originalFetch;
  }
}

{
  const calls = [];
  const originalFetch = globalThis.fetch;
  const fullShard = Uint8Array.from({ length: 16 }, (_, index) => index);
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url: String(url), init });
    return {
      ok: true,
      status: 200,
      arrayBuffer: async () => fullShard.buffer.slice(0),
      text: async () => '{"ok":true}',
    };
  };
  try {
    const manifest = {
      modelId: 'artifact-http-ignored-range-test',
      hashAlgorithm: 'blake3',
      shards: [{ filename: 'shard_00000.bin', size: 16, hash: null }],
    };
    const storageContext = createHttpArtifactStorageContext('https://example.com/model', manifest, {
      verifyHashes: false,
    });
    const bytes = new Uint8Array(await storageContext.loadShardRange(0, 5, 4));
    assert.deepEqual(Array.from(bytes), [5, 6, 7, 8]);
    assert.equal(bytes.byteOffset, 0);
    assert.equal(calls[0].init.headers.Range, 'bytes=5-8');
  } finally {
    globalThis.fetch = originalFetch;
  }
}

{
  const calls = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url: String(url), init });
    const range = String(init?.headers?.Range || '');
    const match = /^bytes=(\d+)-(\d+)$/.exec(range);
    assert.ok(match, `expected range header, got ${range}`);
    const start = Number(match[1]);
    const end = Number(match[2]);
    return {
      ok: true,
      status: 206,
      arrayBuffer: async () => Uint8Array.from(
        { length: end - start + 1 },
        (_, index) => start + index
      ).buffer,
      text: async () => '{"ok":true}',
    };
  };
  try {
    const manifest = {
      modelId: 'artifact-http-range-block-cache-test',
      hashAlgorithm: 'blake3',
      shards: [{ filename: 'shard_00000.bin', size: 16, hash: null }],
    };
    const storageContext = createHttpArtifactStorageContext('https://example.com/model', manifest, {
      verifyHashes: false,
      rangeCacheBlockBytes: 4,
      rangeCacheMaxBytes: 8,
      rangeCacheMinBytes: 2,
    });
    const first = new Uint8Array(await storageContext.loadShardRange(0, 1, 2));
    const second = new Uint8Array(await storageContext.loadShardRange(0, 2, 2));
    assert.deepEqual(Array.from(first), [1, 2]);
    assert.deepEqual(Array.from(second), [2, 3]);
    assert.equal(calls.length, 1);
    assert.equal(calls[0].init.cache, 'no-store');
    assert.equal(calls[0].init.headers.Range, 'bytes=0-3');
  } finally {
    globalThis.fetch = originalFetch;
  }
}

console.log('artifact-storage-context.test: ok');

// Diagnostics-only WS2b telemetry: 4 exact counter fixtures, in-flight & retry semantics,
// logical I/O coverage (loadShard, streamRange remainder, readInto), and phase finalization.
{
  const makeShard = (seed, len = 64) => Uint8Array.from({ length: len }, (_, i) => (i * 11 + seed) & 255);
  const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');

  // Fixture 1: Overlapping-read premature drop (NOT FIFO eviction).
  // 64 B shards, 128 B cap, startReadAhead, demand s0 [0,40), [16,40), [40,64).
  {
    const s0 = makeShard(0), s1 = makeShard(1);
    const stored = { 's0.bin': s0, 's1.bin': s1 };
    const reads = [];
    const ctx = createArtifactStorageContext({
      manifest: {
        modelId: 'ws2b-fixture-1', hashAlgorithm: 'sha256',
        shards: [
          { filename: 's0.bin', size: 64, hash: sha(s0) },
          { filename: 's1.bin', size: 64, hash: sha(s1) },
        ],
      },
      verifyHashes: true, retainedVerifiedBytes: 128, retainedReadAhead: true,
      async readRange(p, o, l) { reads.push([p, o, l]); return stored[p].slice(o, o + l); },
    });
    ctx.startReadAhead();
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(0, 0, 40)), s0.slice(0, 40));
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(0, 16, 24)), s0.slice(16, 40));
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(0, 40, 24)), s0.slice(40, 64));
    assert.deepEqual(reads, [['s0.bin', 0, 64], ['s1.bin', 0, 64], ['s0.bin', 40, 24]]);

    const preRelease = ctx.getStorageTelemetry();
    assert.equal(preRelease.retained.counters.firstDemandShards, 1);
    assert.equal(preRelease.retained.counters.firstDemandBytes, 64);
    assert.equal(preRelease.retained.counters.prefetchIssuedShards, 1);
    assert.equal(preRelease.retained.counters.prefetchIssuedBytes, 64);
    assert.equal(preRelease.retained.counters.prefetchDemandedShards, 0);
    assert.equal(preRelease.retained.counters.prefetchDemandedBytes, 0);
    assert.equal(preRelease.retained.counters.retainedHitCount, 2);
    assert.equal(preRelease.retained.counters.retainedHitBytes, 64);
    assert.equal(preRelease.retained.counters.repeatedRangeCount, 1);
    assert.equal(preRelease.retained.counters.repeatedRangeBytes, 24);
    assert.equal(preRelease.retained.counters.unreadExhaustedDropShards, 1);
    assert.equal(preRelease.retained.counters.prematureUnreadDropShards, 1);
    assert.equal(preRelease.retained.counters.prematureUnreadDropUniqueUnreadBytes, 24);
    assert.equal(preRelease.retained.counters.evictedBeforeDemandShards, 0);
    assert.equal(preRelease.retained.counters.evictedPartiallyReadShards, 0);
    assert.equal(preRelease.retained.counters.retainedMissAfterPrematureDropCount, 1);
    assert.equal(preRelease.retained.counters.retainedMissAfterPrematureDropBytes, 24);
    assert.equal(preRelease.logicalIo.counters.retainedVerifyReadCount, 2);
    assert.equal(preRelease.logicalIo.counters.retainedVerifyReadBytes, 128);
    assert.equal(preRelease.logicalIo.counters.fallbackRangeReadCount, 1);
    assert.equal(preRelease.logicalIo.counters.fallbackRangeReadBytes, 24);
    assert.equal(preRelease.retained.gauges.pendingUnusedPrefetchShards, 1);
    assert.equal(preRelease.retained.gauges.pendingUnusedPrefetchBytes, 64);
    assert.equal(preRelease.retained.counters.unusedPrefetchShards, 0);

    ctx.releaseRetainedSources();
    const afterFirstRelease = ctx.getStorageTelemetry();
    assert.equal(afterFirstRelease.retained.counters.unusedPrefetchShards, 1);
    assert.equal(afterFirstRelease.retained.counters.unusedPrefetchBytes, 64);
    assert.equal(afterFirstRelease.retained.gauges.pendingUnusedPrefetchShards, 0);
    assert.equal(afterFirstRelease.retained.gauges.released, true);
    // Idempotent second release must not alter any counter.
    ctx.releaseRetainedSources();
    assert.deepEqual(ctx.getStorageTelemetry(), afterFirstRelease);
  }

  // Fixture 2: Non-evicting prefetch vs demand FIFO eviction:
  // s0[0,4) retains s0 + prefetches s1 (128 B). s2[0,4) demands s2 (demand FIFO-evicts s0, 60 B unread),
  // while s3 prefetch does NOT evict s1 (evictedBeforeDemandShards === 0). Demanding s3 then FIFO-evicts s1.
  {
    const shards = [0, 1, 2, 3].map((i) => makeShard(i + 10));
    const stored = Object.fromEntries(shards.map((b, i) => [`s${i}.bin`, b]));
    const ctx = createArtifactStorageContext({
      manifest: {
        modelId: 'ws2b-fixture-2', hashAlgorithm: 'sha256',
        shards: shards.map((b, i) => ({ filename: `s${i}.bin`, size: 64, hash: sha(b) })),
      },
      verifyHashes: true, retainedVerifiedBytes: 128, retainedReadAhead: true,
      async readRange(p, o, l) { return stored[p].slice(o, o + l); },
    });
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(0, 0, 4)), shards[0].slice(0, 4));
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(2, 0, 4)), shards[2].slice(0, 4));
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(0, 4, 4)), shards[0].slice(4, 8));
    const beforeS3 = ctx.getStorageTelemetry();
    assert.equal(beforeS3.retained.counters.evictedPartiallyReadShards, 1);
    assert.equal(beforeS3.retained.counters.evictedPartiallyReadUnreadBytes, 60);
    assert.equal(beforeS3.retained.counters.evictedBeforeDemandShards, 0, 'prefetch must never FIFO-evict s1');
    assert.equal(beforeS3.retained.counters.evictedBeforeDemandBytes, 0);
    assert.equal(beforeS3.retained.counters.retainedMissAfterEvictionCount, 1);
    assert.equal(beforeS3.retained.counters.retainedMissAfterEvictionBytes, 4);
    assert.equal(beforeS3.retained.counters.retainedMissAfterPrematureDropCount, 0);
    assert.equal(beforeS3.retained.counters.retainedMissAfterReleaseCount, 0);
    assert.equal(beforeS3.logicalIo.counters.fallbackRangeReadCount, 1);
    assert.equal(beforeS3.logicalIo.counters.fallbackRangeReadBytes, 4);
    // Demand on s3 (not prefetch) FIFO-evicts un-demanded s1 cleanly.
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(3, 0, 4)), shards[3].slice(0, 4));
    const snap = ctx.getStorageTelemetry();
    assert.equal(snap.retained.counters.evictedBeforeDemandShards, 1);
    assert.equal(snap.retained.counters.evictedBeforeDemandBytes, 64);
  }

  // Fixture 3: Never-retained shard (cap 64, verificationBufferBytes 128, 64 B shard).
  // Two non-overlapping 4 B requests -> whole64 + 4 + 4, ZERO after-release/eviction misses.
  {
    const s0 = makeShard(30);
    const reads = [];
    const ctx = createArtifactStorageContext({
      manifest: {
        modelId: 'ws2b-fixture-3', hashAlgorithm: 'sha256',
        shards: [{ filename: 's0.bin', size: 64, hash: sha(s0) }],
      },
      verifyHashes: true, retainedVerifiedBytes: 64, verificationBufferBytes: 128,
      async readRange(p, o, l) { reads.push([p, o, l]); return s0.slice(o, o + l); },
    });
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(0, 0, 4)), s0.slice(0, 4));
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(0, 4, 4)), s0.slice(4, 8));
    assert.deepEqual(reads, [['s0.bin', 0, 64], ['s0.bin', 0, 4], ['s0.bin', 4, 4]]);
    const snap = ctx.getStorageTelemetry();
    assert.equal(snap.logicalIo.counters.bufferedVerifyReadCount, 1);
    assert.equal(snap.logicalIo.counters.bufferedVerifyReadBytes, 64);
    assert.equal(snap.logicalIo.counters.fallbackRangeReadCount, 2);
    assert.equal(snap.logicalIo.counters.fallbackRangeReadBytes, 8);
    assert.equal(snap.retained.counters.firstDemandShards, 0);
    assert.equal(snap.retained.counters.retainedMissAfterReleaseCount, 0);
    assert.equal(snap.retained.counters.retainedMissAfterEvictionCount, 0);
    assert.equal(snap.retained.counters.retainedMissAfterPrematureDropCount, 0);
    assert.equal(snap.retained.counters.unretainedRangeReadCount, 2);
    assert.equal(snap.retained.counters.unretainedRangeReadBytes, 8);
  }

  // Fixture 4: Mock HTTP block=16, max=64, min=1, concurrent offsets 0/4 then 8 (len 3 each):
  // logical 9 B, one Range 0-15, 16 B body on 206 vs 64 B body on ignored-Range 200;
  // preflight distinguished and metadata excluded from shard httpTransport.
  for (const status of [206, 200]) {
    const fullShard = makeShard(50, 64);
    const originalFetch = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => {
      if (String(url).endsWith('tensors.json')) {
        return { ok: true, status: 200, text: async () => '{}' };
      }
      const match = /^bytes=(\d+)-(\d+)$/.exec(String(init?.headers?.Range || ''));
      assert.ok(match, 'expected Range header on shard fetch');
      const start = Number(match[1]);
      const end = Number(match[2]);
      const body = status === 206 ? fullShard.slice(start, end + 1) : fullShard.slice();
      return { ok: true, status, arrayBuffer: async () => body.buffer.slice(0) };
    };
    try {
      const ctx = createHttpArtifactStorageContext('https://example.com/ws2b', {
        modelId: `ws2b-fixture-4-${status}`, hashAlgorithm: 'sha256', tensorsFile: 'tensors.json',
        shards: [{ filename: 's0.bin', size: 64, hash: null }],
      }, { verifyHashes: false, rangeCacheBlockBytes: 16, rangeCacheMaxBytes: 64, rangeCacheMinBytes: 1 });
      const [a, b] = await Promise.all([ctx.loadShardRange(0, 0, 3), ctx.loadShardRange(0, 4, 3)]);
      const c = await ctx.loadShardRange(0, 8, 3);
      assert.deepEqual(new Uint8Array(a), fullShard.slice(0, 3));
      assert.deepEqual(new Uint8Array(b), fullShard.slice(4, 7));
      assert.deepEqual(new Uint8Array(c), fullShard.slice(8, 11));
      assert.equal(await ctx.loadTensorsJson(), '{}');
      const dataOnly = ctx.getStorageTelemetry();
      assert.equal(dataOnly.logicalIo.counters.fallbackRangeReadCount, 3);
      assert.equal(dataOnly.logicalIo.counters.fallbackRangeReadBytes, 9);
      assert.equal(dataOnly.httpTransport.scope, 'shard-fetch-only');
      assert.equal(dataOnly.httpTransport.cacheMode, 'no-store');
      assert.equal(dataOnly.httpTransport.rangeBlockCache.enabled, true);
      assert.equal(dataOnly.httpTransport.counters.requestsIssued, 1);
      assert.equal(dataOnly.httpTransport.counters.dataRequestsIssued, 1);
      assert.equal(dataOnly.httpTransport.counters.preflightRequestsIssued, 0);
      assert.equal(dataOnly.httpTransport.counters.responsesCompleted, 1);
      assert.equal(dataOnly.httpTransport.counters.rawBodyBytesReceived, status === 206 ? 16 : 64);
      if (status === 206) {
        assert.equal(dataOnly.httpTransport.counters.partial206Responses, 1);
        assert.equal(dataOnly.httpTransport.counters.partial206BodyBytes, 16);
        assert.equal(dataOnly.httpTransport.counters.ignoredRange200Responses, 0);
      } else {
        assert.equal(dataOnly.httpTransport.counters.ignoredRange200Responses, 1);
        assert.equal(dataOnly.httpTransport.counters.ignoredRange200BodyBytes, 64);
        assert.equal(dataOnly.httpTransport.counters.partial206Responses, 0);
      }
      await ctx.preflight();
      const afterPreflight = ctx.getStorageTelemetry();
      assert.equal(afterPreflight.logicalIo.counters.preflightReadCount, 1);
      assert.equal(afterPreflight.logicalIo.counters.preflightReadBytes, 1);
      assert.equal(afterPreflight.httpTransport.counters.preflightRequestsIssued, 1);
      assert.equal(afterPreflight.httpTransport.counters.dataRequestsIssued, 1);
      assert.equal(afterPreflight.httpTransport.gauges.pendingRequests, 0);
    } finally {
      globalThis.fetch = originalFetch;
    }
  }

  // In-flight eviction, reserved vs resident peaks, rejected task retry,
  // loadShard direct verify, streamRange remainder, readInto, and phase finalization.
  {
    const s0 = makeShard(70), s1 = makeShard(71), s2 = makeShard(72);
    const stored = { 's0.bin': s0, 's1.bin': s1, 's2.bin': s2 };
    let resolveS0;
    let blockS0 = true;
    let failS1 = true;
    const ctx = createArtifactStorageContext({
      manifest: {
        modelId: 'ws2b-lifecycle-phases', hashAlgorithm: 'sha256',
        shards: [
          { filename: 's0.bin', size: 64, hash: sha(s0) },
          { filename: 's1.bin', size: 64, hash: sha(s1) },
          { filename: 's2.bin', size: 64, hash: sha(s2) },
        ],
      },
      verifyHashes: true, retainedVerifiedBytes: 128, retainedReadAhead: true,
      async readRange(p, o, l) {
        if (p === 's0.bin' && o === 0 && l === 64 && blockS0) {
          blockS0 = false;
          await new Promise((r) => { resolveS0 = r; });
        }
        if (p === 's1.bin' && failS1) {
          const bad = s1.slice();
          bad[0] ^= 1;
          return bad.slice(o, o + l);
        }
        return stored[p].slice(o, o + l);
      },
      async readInto(p, o, dst) {
        dst.set(stored[p].subarray(o, o + dst.byteLength));
        return dst.byteLength;
      },
      async *streamRange(p, o, l) {
        yield stored[p].subarray(o, o + l);
      },
    });
    const timing = createPipelineLoadTiming('ws2b-lifecycle-phases');
    // Pre-load: startReadAhead is demand-driven (no blind shard-0 seed).
    ctx.startReadAhead();
    const preLoad = ctx.getStorageTelemetry();
    assert.equal(preLoad.retained.gauges.reservedBytes, 0);
    assert.equal(preLoad.retained.gauges.residentBytes, 0);
    assert.equal(preLoad.retained.gauges.inFlightCount, 0);
    recordPipelineStorageCheckpoint(timing, ctx, 'beforeLoadWeights');

    // loadWeights: demand s0 (starts s0 in-flight + prefetches failing s1), resolve s0, fail + retry s1.
    const s0Promise = ctx.loadShardRange(0, 0, 8);
    const midFlight = ctx.getStorageTelemetry();
    assert.equal(midFlight.retained.gauges.reservedBytes, 128);
    assert.equal(midFlight.retained.gauges.peakReservedBytes, 128);
    assert.equal(midFlight.retained.gauges.residentBytes, 0);
    assert.equal(midFlight.retained.gauges.inFlightCount >= 1, true);
    resolveS0();
    assert.deepEqual(new Uint8Array(await s0Promise), s0.slice(0, 8));
    await assert.rejects(ctx.loadShardRange(1, 0, 8), /hash mismatch/);
    failS1 = false;
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(1, 0, 8)), s1.slice(0, 8));
    recordPipelineStorageCheckpoint(timing, ctx, 'afterLoadWeights');

    // Between load and warm: direct loadShard verify on s2.
    assert.deepEqual(new Uint8Array(await ctx.loadShard(2)), s2);
    recordPipelineStorageCheckpoint(timing, ctx, 'beforeWarmGeneration');

    // warmGeneration: demand s2 (hits retained s2 or demands it cleanly) -> preRelease still pre-release!
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(2, 0, 16)), s2.slice(0, 16));
    recordPipelineStorageCheckpoint(timing, ctx, 'afterWarmGeneration');
    recordPipelineStorageCheckpoint(timing, ctx, 'preRelease');
    assert.equal(timing.details.storage.status, 'pre-release');
    assert.equal(timing.details.storage.final, null);

    // Outer owner releases and finalizes synchronously, then exercises fallback readInto & streamRange remainder.
    ctx.releaseRetainedSources();
    const dst = new Uint8Array(4);
    assert.equal(await ctx.loadShardRangeInto(0, 8, dst), 4);
    assert.deepEqual(dst, s0.slice(8, 12));
    const streamed = [];
    for await (const chunk of ctx.streamShardRange(0, 12, 8, { chunkBytes: 4 })) streamed.push(...chunk);
    assert.deepEqual(streamed, [...s0.slice(12, 20)]);
    finalizePipelineStorageTelemetry(timing, ctx);

    const report = timing.details.storage;
    assert.equal(report.status, 'post-release');
    assert.equal(report.final.logicalIo.counters.loadShardDirectVerifyCount, 1);
    assert.equal(report.final.logicalIo.counters.loadShardDirectVerifyBytes, 64);
    assert.equal(report.final.logicalIo.counters.fallbackReadIntoCount, 1);
    assert.equal(report.final.logicalIo.counters.fallbackReadIntoBytes, 4);
    assert.equal(report.final.logicalIo.counters.fallbackStreamRemainderCount, 1);
    assert.equal(report.final.logicalIo.counters.fallbackStreamRemainderBytes, 8);
    assert.equal(report.final.retained.counters.failedRetainedShards >= 1, true);
    assert.equal(report.final.retained.gauges.peakReservedBytes >= report.final.retained.gauges.peakResidentBytes, true);
    assert.equal(report.final.retained.gauges.inFlightCount, 0);
    assert.equal(report.final.logicalIo.gauges.pendingOps, 0);
    // Monotonic phase counter deltas must sum identically to final counters.
    for (const bucket of ['logicalIo', 'retained']) {
      for (const [key, finalVal] of Object.entries(report.final[bucket].counters)) {
        const sum = (report.phases.preLoad?.[bucket]?.[key] ?? 0)
          + (report.phases.loadWeights?.[bucket]?.[key] ?? 0)
          + (report.phases.betweenLoadAndWarm?.[bucket]?.[key] ?? 0)
          + (report.phases.warmGeneration?.[bucket]?.[key] ?? 0)
          + (report.phases.residualPreRelease?.[bucket]?.[key] ?? 0)
          + (report.phases.postRelease?.[bucket]?.[key] ?? 0);
        assert.equal(sum, finalVal, `Phase sum mismatch for ${bucket}.${key}: ${sum} !== ${finalVal}`);
      }
    }
  }

  // In-flight FIFO eviction + in-flight release must settle gauges cleanly without inflating residentBytes.
  {
    const shards = [0, 1, 2].map((i) => makeShard(90 + i));
    const stored = Object.fromEntries(shards.map((b, i) => [`s${i}.bin`, b]));
    const gates = {};
    const ctx = createArtifactStorageContext({
      manifest: {
        modelId: 'ws2b-inflight-eviction', hashAlgorithm: 'sha256',
        shards: shards.map((b, i) => ({ filename: `s${i}.bin`, size: 64, hash: sha(b) })),
      },
      verifyHashes: true, retainedVerifiedBytes: 128, retainedReadAhead: true,
      async readRange(p, o, l) {
        if (o === 0 && l === 64 && !gates[p]) {
          await new Promise((r) => { gates[p] = r; });
        }
        return stored[p].slice(o, o + l);
      },
    });
    // Demand s0 (in-flight + prefetches in-flight s1 -> 128 B reserved), then demand s2 (demand FIFO-evicts in-flight s0!).
    const p0 = ctx.loadShardRange(0, 0, 4);
    const p2 = ctx.loadShardRange(2, 0, 4);
    const mid = ctx.getStorageTelemetry();
    assert.equal(mid.retained.counters.evictedInFlightShards, 1);
    assert.equal(mid.retained.counters.evictedBeforeDemandShards, 0);
    assert.equal(mid.retained.gauges.reservedBytes, 128);
    assert.equal(mid.retained.gauges.residentBytes, 0);
    // Release s1 & s2 while still in-flight!
    ctx.releaseRetainedSources();
    const afterRel = ctx.getStorageTelemetry();
    assert.equal(afterRel.retained.counters.releasedInFlightShards, 2);
    assert.equal(afterRel.retained.counters.unusedPrefetchShards, 1);
    assert.equal(afterRel.retained.gauges.reservedBytes, 0);
    // Now resolve all 3 in-flight promises: p0 and p2 still complete and residentBytes stays 0!
    gates['s0.bin']();
    gates['s1.bin']();
    gates['s2.bin']();
    assert.deepEqual(new Uint8Array(await p0), shards[0].slice(0, 4));
    assert.deepEqual(new Uint8Array(await p2), shards[2].slice(0, 4));
    for (let spin = 0; spin < 50 && ctx.getStorageTelemetry().retained.gauges.inFlightCount > 0; spin++) {
      await new Promise((r) => setTimeout(r, 2));
    }
    const settled = ctx.getStorageTelemetry();
    assert.equal(settled.retained.gauges.inFlightCount, 0);
    assert.equal(settled.retained.gauges.inFlightBytes, 0);
    assert.equal(settled.retained.gauges.residentBytes, 0);
    assert.equal(settled.retained.gauges.peakResidentBytes, 0);
    assert.equal(settled.retained.gauges.peakReservedBytes, 128);
    assert.equal(settled.logicalIo.gauges.pendingOps, 0);
  }

  // Repro 1: Fully consumed shard (0..64) followed by re-read (0..4) must record
  // retainedMissAfterFullRead (NOT retainedMissAfterPrematureDrop!).
  {
    const s0 = makeShard(110, 64);
    const ctx = createArtifactStorageContext({
      manifest: {
        modelId: 'ws2b-full-read-then-reread', hashAlgorithm: 'sha256',
        shards: [{ filename: 's0.bin', size: 64, hash: sha(s0) }],
      },
      verifyHashes: true, retainedVerifiedBytes: 128,
      async readRange(_p, o, l) { return s0.slice(o, o + l); },
    });
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(0, 0, 64)), s0);
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(0, 0, 4)), s0.slice(0, 4));
    const snap = ctx.getStorageTelemetry();
    assert.equal(snap.retained.counters.unreadExhaustedDropShards, 1);
    assert.equal(snap.retained.counters.prematureUnreadDropShards, 0);
    assert.equal(snap.retained.counters.prematureUnreadDropUniqueUnreadBytes, 0);
    assert.equal(snap.retained.counters.retainedMissAfterPrematureDropCount, 0);
    assert.equal(snap.retained.counters.retainedMissAfterPrematureDropBytes, 0);
    assert.equal(snap.retained.counters.retainedMissAfterFullReadCount, 1);
    assert.equal(snap.retained.counters.retainedMissAfterFullReadBytes, 4);
    assert.equal(snap.retained.counters.retainedMissAfterUnknownDropCount, 0);
  }

  // Repro 2: Interval cap truncation (1026 B shard read via even bytes 0..1024 then odd 1..1025)
  // must suppress false premature/partial unread claims across unread-exhausted, FIFO, and release.
  {
    const s0 = makeShard(120, 1026);
    const ctx = createArtifactStorageContext({
      manifest: {
        modelId: 'ws2b-interval-cap-truncation', hashAlgorithm: 'sha256',
        shards: [{ filename: 's0.bin', size: 1026, hash: sha(s0) }],
      },
      verifyHashes: true, retainedVerifiedBytes: 2052,
      async readRange(_p, o, l) { return s0.slice(o, o + l); },
    });
    for (let o = 0; o < 1026; o += 2) await ctx.loadShardRange(0, o, 1);
    for (let o = 1; o < 1026; o += 2) await ctx.loadShardRange(0, o, 1);
    await ctx.loadShardRange(0, 0, 4);
    const snap = ctx.getStorageTelemetry();
    assert.equal(snap.retained.counters.intervalTrackingTruncations, 1);
    assert.equal(snap.retained.counters.unreadExhaustedDropShards, 1);
    assert.equal(snap.retained.counters.prematureUnreadDropShards, 0);
    assert.equal(snap.retained.counters.prematureUnreadDropUniqueUnreadBytes, 0);
    assert.equal(snap.retained.counters.unreadExhaustedUnknownCoverageShards, 1);
    assert.equal(snap.retained.counters.retainedMissAfterPrematureDropCount, 0);
    assert.equal(snap.retained.counters.retainedMissAfterUnknownDropCount, 1);
    assert.equal(snap.retained.counters.retainedMissAfterUnknownDropBytes, 4);

    // Also verify truncation suppresses partial unread claims on release and FIFO eviction.
    const s1 = makeShard(121, 1026), s2 = makeShard(122, 1026);
    const stored2 = { 's0.bin': s0, 's1.bin': s1, 's2.bin': s2 };
    const ctxRel = createArtifactStorageContext({
      manifest: {
        modelId: 'ws2b-interval-cap-release-fifo', hashAlgorithm: 'sha256',
        shards: [
          { filename: 's0.bin', size: 1026, hash: sha(s0) },
          { filename: 's1.bin', size: 1026, hash: sha(s1) },
          { filename: 's2.bin', size: 1026, hash: sha(s2) },
        ],
      },
      verifyHashes: true, retainedVerifiedBytes: 2052, retainedReadAhead: true,
      async readRange(p, o, l) { return stored2[p].slice(o, o + l); },
    });
    for (let o = 0; o < 1026; o += 2) await ctxRel.loadShardRange(0, o, 1);
    // Demand s2 -> FIFO-evicts truncated s0!
    await ctxRel.loadShardRange(2, 0, 1);
    for (let o = 2; o < 1026; o += 2) await ctxRel.loadShardRange(2, o, 1);
    ctxRel.releaseRetainedSources();
    const relSnap = ctxRel.getStorageTelemetry();
    assert.equal(relSnap.retained.counters.evictedPartiallyReadShards, 0);
    assert.equal(relSnap.retained.counters.evictedPartiallyReadUnreadBytes, 0);
    assert.equal(relSnap.retained.counters.evictedUnknownCoverageShards, 1);
    assert.equal(relSnap.retained.counters.releasedPartiallyReadShards, 0);
    assert.equal(relSnap.retained.counters.releasedPartiallyReadUnreadBytes, 0);
    assert.equal(relSnap.retained.counters.releasedUnknownCoverageShards, 1);
  }

  // Repro 3: streamShardRange with streamRange present attributes the full delegated remainder (24 B)
  // to retainedMissAfterPrematureDropBytes, matching fallbackStreamRemainderBytes (24 B).
  {
    const s0 = makeShard(130, 64);
    const ctx = createArtifactStorageContext({
      manifest: {
        modelId: 'ws2b-stream-delegation-miss', hashAlgorithm: 'sha256',
        shards: [{ filename: 's0.bin', size: 64, hash: sha(s0) }],
      },
      verifyHashes: true, retainedVerifiedBytes: 128,
      async readRange(_p, o, l) { return s0.slice(o, o + l); },
      async *streamRange(_p, o, l) { yield s0.subarray(o, o + l); },
    });
    await ctx.loadShardRange(0, 0, 40);
    await ctx.loadShardRange(0, 16, 24);
    const streamed = [];
    for await (const chunk of ctx.streamShardRange(0, 40, 24, { chunkBytes: 4 })) streamed.push(...chunk);
    assert.deepEqual(streamed, [...s0.slice(40, 64)]);
    const snap = ctx.getStorageTelemetry();
    assert.equal(snap.retained.counters.prematureUnreadDropShards, 1);
    assert.equal(snap.retained.counters.prematureUnreadDropUniqueUnreadBytes, 24);
    assert.equal(snap.retained.counters.retainedMissAfterPrematureDropCount, 1);
    assert.equal(snap.retained.counters.retainedMissAfterPrematureDropBytes, 24);
    assert.equal(snap.logicalIo.counters.fallbackStreamRemainderCount, 1);
    assert.equal(snap.logicalIo.counters.fallbackStreamRemainderBytes, 24);
  }

  // WS2c scoped retainedReadAhead: defaults to true everywhere, fails closed on non-boolean,
  // suppresses BOTH startReadAhead seed and retain(next) lookahead when false, and is set false
  // on profiles/qwen3-6-35b-a3b-q4_0-candidate while preserving explicit true overrides.
  {
    assert.equal(DEFAULT_SHARD_CACHE_CONFIG.retainedReadAhead, true);
    assert.equal(resolveShardRetainedReadAhead(undefined), true);
    assert.equal(resolveShardRetainedReadAhead(true), true);
    assert.equal(resolveShardRetainedReadAhead(false), false);
    for (const invalid of ['false', 'true', 0, 1, null]) {
      assert.throws(() => resolveShardRetainedReadAhead(invalid), /must be a boolean/);
    }
    const candidateProfile = JSON.parse(readFileSync(
      new URL('../../src/config/runtime/profiles/qwen3-6-35b-a3b-q4_0-candidate.json', import.meta.url),
      'utf8'
    ));
    assert.equal(candidateProfile.runtime?.loading?.shardCache?.retainedReadAhead, true);

    const shards = [0, 1, 2, 3].map((i) => makeShard(150 + i));
    const stored = Object.fromEntries(shards.map((b, i) => [`s${i}.bin`, b]));
    const reads = [];
    const ctx = createArtifactStorageContext({
      manifest: {
        modelId: 'ws2c-demand-only-scoped', hashAlgorithm: 'sha256',
        shards: shards.map((b, i) => ({ filename: `s${i}.bin`, size: 64, hash: sha(b) })),
      },
      verifyHashes: true, retainedVerifiedBytes: 128, retainedReadAhead: false,
      async readRange(p, o, l) { reads.push([p, o, l]); return stored[p].slice(o, o + l); },
    });
    // Calling startReadAhead() is a no-op when retainedReadAhead is false.
    ctx.startReadAhead();
    assert.deepEqual(reads, [], 'retainedReadAhead: false must not issue read-ahead seed');
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(0, 0, 4)), shards[0].slice(0, 4));
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(2, 0, 4)), shards[2].slice(0, 4));
    // Without speculative s1 prefetch, s0 and s2 both fit in 128 B so s0[4,8) hits RAM!
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(0, 4, 4)), shards[0].slice(4, 8));
    assert.deepEqual(reads, [['s0.bin', 0, 64], ['s2.bin', 0, 64]]);
    const mid = ctx.getStorageTelemetry();
    assert.equal(mid.retained.counters.prefetchIssuedShards, 0);
    assert.equal(mid.retained.counters.prefetchIssuedBytes, 0);
    assert.equal(mid.retained.counters.evictedBeforeDemandShards, 0);
    assert.equal(mid.retained.counters.evictedPartiallyReadShards, 0);
    assert.equal(mid.retained.counters.firstDemandShards, 2);
    assert.equal(mid.retained.counters.retainedHitCount, 3);
    assert.equal(mid.retained.counters.retainedHitBytes, 12);
    assert.equal(mid.retained.gauges.peakReservedBytes, 128);
    assert.equal(mid.retained.gauges.peakResidentBytes, 128);
    assert.equal(mid.logicalIo.counters.fallbackRangeReadCount, 0);

    // Demanding a 3rd shard (s3) cleanly FIFO-evicts s0 (56 B unread), then s0[8,12) falls back to readRange.
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(3, 0, 4)), shards[3].slice(0, 4));
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(0, 8, 4)), shards[0].slice(8, 12));
    const afterFifo = ctx.getStorageTelemetry();
    assert.equal(afterFifo.retained.counters.prefetchIssuedShards, 0);
    assert.equal(afterFifo.retained.counters.evictedBeforeDemandShards, 0);
    assert.equal(afterFifo.retained.counters.evictedPartiallyReadShards, 1);
    assert.equal(afterFifo.retained.counters.evictedPartiallyReadUnreadBytes, 56);
    assert.equal(afterFifo.retained.counters.retainedMissAfterEvictionCount, 1);
    assert.equal(afterFifo.retained.counters.retainedMissAfterEvictionBytes, 4);
    assert.equal(afterFifo.logicalIo.counters.fallbackRangeReadCount, 1);
    assert.equal(afterFifo.logicalIo.counters.fallbackRangeReadBytes, 4);

    // 1-bit tamper still fails closed under retainedReadAhead: false.
    const bad = shards[1].slice();
    bad[9] ^= 1;
    stored['s1.bin'] = bad;
    await assert.rejects(ctx.loadShardRange(1, 0, 4), /hash mismatch/);
    stored['s1.bin'] = shards[1];
    assert.deepEqual(new Uint8Array(await ctx.loadShardRange(1, 0, 4)), shards[1].slice(0, 4));
    ctx.releaseRetainedSources();
    assert.equal(ctx.getStorageTelemetry().retained.counters.unusedPrefetchShards, 0);

    // Non-boolean retainedReadAhead fails closed on constructors.
    assert.throws(() => createArtifactStorageContext({
      manifest: { modelId: 'ws2c-bad-flag', hashAlgorithm: 'sha256', shards: [{ filename: 's0.bin', size: 64, hash: sha(shards[0]) }] },
      verifyHashes: true, retainedVerifiedBytes: 128, retainedReadAhead: 'false',
      async readRange() { return shards[0]; },
    }), /must be a boolean/);

    // Harness propagation: default true (prefetches), false profile (0 prefetches), explicit true override (prefetches).
    const originalFetch = globalThis.fetch;
    const savedConfig = structuredClone(getRuntimeConfig());
    const httpManifest = {
      modelId: 'ws2c-http-propagation', hashAlgorithm: 'sha256',
      shards: shards.map((b, i) => ({ filename: `s${i}.bin`, size: 64, hash: sha(b) })),
    };
    try {
      for (const [label, shardCachePatch, expectPrefetches] of [
        ['default-true', { retainedVerifiedBytes: 128 }, 1],
        ['profile-false', { retainedVerifiedBytes: 128, retainedReadAhead: false }, 0],
        ['explicit-true', { retainedVerifiedBytes: 128, retainedReadAhead: true }, 1],
      ]) {
        const httpCalls = [];
        globalThis.fetch = async (url, init = {}) => {
          httpCalls.push({ url: String(url), range: init?.headers?.Range ?? null });
          const name = String(url).split('/').pop();
          return { ok: true, status: 206, arrayBuffer: async () => stored[name].buffer.slice(0) };
        };
        resetRuntimeConfig();
        setRuntimeConfig({ loading: { shardCache: { verifyHashes: true, ...shardCachePatch } } });
        const httpCtx = createHarnessShardStorageContext('https://example.com/ws2c', httpManifest, () => {}, { loadMode: 'http' });
        httpCtx.startReadAhead();
        assert.deepEqual(new Uint8Array(await httpCtx.loadShardRange(0, 0, 8)), shards[0].slice(0, 8), label);
        const snap = httpCtx.getStorageTelemetry();
        assert.equal(snap.retained.counters.prefetchIssuedShards, expectPrefetches, label);
        assert.equal(httpCalls.length, expectPrefetches > 0 ? 2 : 1, label);
        httpCtx.releaseRetainedSources();
      }
    } finally {
      globalThis.fetch = originalFetch;
      resetRuntimeConfig();
      setRuntimeConfig(savedConfig);
    }
  }
}

// The extracted Node reader must recover from a failed open, retain exact ranges,
// and close all owned handles without weakening the storage context's lifecycle.
{
  const root = mkdtempSync(path.join(tmpdir(), 'doppler-node-reader-'));
  const file = path.join(root, 'late.bin'), access = createNodeFileAccess();
  try {
    await assert.rejects(access.getSize(file), { code: 'ENOENT' });
    writeFileSync(file, new Uint8Array([7, 8, 9, 10]));
    assert.equal(await access.getSize(new URL('file://' + file)), 4);
    assert.deepEqual(new Uint8Array(await access.readRange(file, 1, 2)), new Uint8Array([8, 9]));
    assert.equal((await access.readRange(file, 100, 2)).byteLength, 0);
  } finally { await access.close();rmSync(root, {recursive:true,force:true}); }
}

// WS2f: public streamShardRange stays isolated by default (mutation and transfer
// safe), loadShardRangeInto uses the zero-copy retained view internally, and
// audited internal consumers opt into zero-copy views via borrowRetainedView: true.
{
  const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');
  const rawBytes = Uint8Array.from({ length: 64 }, (_, i) => i + 1);
  const rawHash = sha(rawBytes);

  // 1) Public streamShardRange default isolation: mutating chunk.fill(...) or
  // transferring chunk.buffer must not corrupt or detach the retained shard.
  for (const mode of ['mutate', 'transfer']) {
    let readCount = 0;
    const ctx = createArtifactStorageContext({
      manifest: {
        modelId: `ws2f-public-stream-${mode}`,
        hashAlgorithm: 'sha256',
        shards: [{ filename: 's0.bin', size: 64, hash: rawHash }],
      },
      verifyHashes: true,
      retainedVerifiedBytes: 128,
      retainedReadAhead: false,
      async readRange(_p, o, l) {
        readCount += 1;
        return rawBytes.slice(o, o + l).buffer;
      },
    });
    const chunks = [];
    for await (const chunk of ctx.streamShardRange(0, 8, 4, { chunkBytes: 4 })) {
      assert.deepEqual([...chunk], [9, 10, 11, 12], `${mode}: initial chunk bytes`);
      assert.equal(chunk.buffer.byteLength, 4, `${mode}: public stream must not expose full 64-byte backing store`);
      if (mode === 'mutate') {
        chunk.fill(0xff);
      } else {
        const cloned = structuredClone(chunk.buffer, { transfer: [chunk.buffer] });
        assert.equal(chunk.buffer.byteLength, 0, 'transfer must detach caller buffer');
        assert.equal(cloned.byteLength, 4);
      }
      chunks.push(chunk);
    }
    assert.equal(chunks.length, 1);
    const reread = new Uint8Array(await ctx.loadShardRange(0, 8, 4));
    assert.deepEqual([...reread], [9, 10, 11, 12], `${mode}: subsequent loadShardRange must return original bytes`);
    assert.equal(readCount, 1, `${mode}: only 1 underlying shard read`);
    ctx.releaseRetainedSources();
  }

  // 2) Public loadShardRange remains caller-owned (mutation + transfer safe).
  {
    let readCount = 0;
    const ctx = createArtifactStorageContext({
      manifest: {
        modelId: 'ws2f-load-shard-range-isolation',
        hashAlgorithm: 'sha256',
        shards: [{ filename: 's0.bin', size: 64, hash: rawHash }],
      },
      verifyHashes: true,
      retainedVerifiedBytes: 128,
      retainedReadAhead: false,
      async readRange(_p, o, l) {
        readCount += 1;
        return rawBytes.slice(o, o + l).buffer;
      },
    });
    const first = await ctx.loadShardRange(0, 4, 8);
    new Uint8Array(first).fill(0xaa);
    structuredClone(first, { transfer: [first] });
    assert.equal(first.byteLength, 0);
    const second = new Uint8Array(await ctx.loadShardRange(0, 4, 8));
    assert.deepEqual([...second], [...rawBytes.subarray(4, 12)]);
    assert.equal(readCount, 1);
    ctx.releaseRetainedSources();
  }

  // 3) Opt-in borrowRetainedView: true shares the retained ArrayBuffer with zero copies,
  // updates telemetry identically, and stays valid after unread-exhausted drop.
  {
    const retainedBacking = rawBytes.slice().buffer;
    let sliceCalls = 0;
    const originalSlice = retainedBacking.slice.bind(retainedBacking);
    retainedBacking.slice = (...args) => {
      sliceCalls += 1;
      return originalSlice(...args);
    };
    const ctx = createArtifactStorageContext({
      manifest: {
        modelId: 'ws2f-borrowed-view-stream',
        hashAlgorithm: 'sha256',
        shards: [{ filename: 's0.bin', size: 64, hash: rawHash }],
      },
      verifyHashes: true,
      retainedVerifiedBytes: 128,
      retainedReadAhead: false,
      async readRange(_p, o, l) {
        assert.equal(o, 0);
        assert.equal(l, 64);
        return retainedBacking;
      },
    });
    const yielded = [];
    for await (const chunk of ctx.streamShardRange(0, 0, 64, { chunkBytes: 20, borrowRetainedView: true })) {
      assert.equal(chunk.buffer, retainedBacking, 'borrowed stream chunk must share retained ArrayBuffer');
      yielded.push(chunk);
    }
    assert.equal(sliceCalls, 0, 'borrowRetainedView stream must not call ArrayBuffer.slice');
    assert.equal(yielded.length, 4);
    assert.deepEqual(yielded.map((c) => c.byteOffset), [0, 20, 40, 60]);
    assert.deepEqual(yielded.map((c) => c.byteLength), [20, 20, 20, 4]);
    const snap = ctx.getStorageTelemetry();
    assert.equal(snap.retained.counters.retainedHitCount, 4);
    assert.equal(snap.retained.counters.retainedHitBytes, 64);
    assert.equal(snap.retained.counters.unreadExhaustedDropShards, 1);
    assert.equal(snap.retained.gauges.residentShards, 0);
    // Yielded views remain valid after unread-exhausted drop removed the Map entry.
    const reassembled = yielded.flatMap((c) => [...c]);
    assert.deepEqual(reassembled, [...rawBytes]);
  }

  // 4) loadShardRangeInto uses direct view without calling ArrayBuffer.slice,
  // keeps destination isolated from retained backing, and preserves short-read errors.
  {
    const retainedBacking = rawBytes.slice().buffer;
    let sliceCalls = 0;
    const originalSlice = retainedBacking.slice.bind(retainedBacking);
    retainedBacking.slice = (...args) => {
      sliceCalls += 1;
      return originalSlice(...args);
    };
    let readIntoCalls = 0;
    const ctx = createArtifactStorageContext({
      manifest: {
        modelId: 'ws2f-readinto-zerocopy',
        hashAlgorithm: 'sha256',
        shards: [{ filename: 's0.bin', size: 64, hash: rawHash }],
      },
      verifyHashes: true,
      retainedVerifiedBytes: 128,
      retainedReadAhead: false,
      async readRange() { return retainedBacking; },
      async readInto(_p, _o, dst) { readIntoCalls += 1; return dst.byteLength; },
    });
    const dst = new Uint8Array(16);
    assert.equal(await ctx.loadShardRangeInto(0, 8, dst), 16);
    assert.equal(sliceCalls, 0, 'loadShardRangeInto must not call ArrayBuffer.slice on retained hit');
    assert.equal(readIntoCalls, 0);
    assert.deepEqual([...dst], [...rawBytes.subarray(8, 24)]);
    // Mutating caller destination must not affect retained source.
    dst.fill(0);
    const verifyDst = new Uint8Array(16);
    assert.equal(await ctx.loadShardRangeInto(0, 8, verifyDst), 16);
    assert.deepEqual([...verifyDst], [...rawBytes.subarray(8, 24)]);
    // A Uint8Array subclass overriding set() must not intercept the retained view.
    class SpyUint8Array extends Uint8Array {
      constructor(length) {
        super(length);
        this.lastInput = null;
      }
      set(input, offset) {
        this.lastInput = input;
        return super.set(input, offset);
      }
    }
    const spyDst = new SpyUint8Array(4);
    assert.equal(await ctx.loadShardRangeInto(0, 8, spyDst), 4);
    assert.equal(spyDst.lastInput, null, 'loadShardRangeInto must bypass destination.set override on retained view');
    assert.deepEqual([...spyDst], [9, 10, 11, 12]);
    assert.deepEqual([...new Uint8Array(await ctx.loadShardRange(0, 8, 4))], [9, 10, 11, 12]);
    ctx.releaseRetainedSources();

    // Clamped boundary edge cases on readRetainedRangeView & short-read error in loadShardRangeInto.
    const shortBacking = Uint8Array.from([10, 20, 30, 40]).buffer;
    const { readRetainedRange, readRetainedRangeView, releaseRetainedSources } = createRetainedSources({
      shardSources: [{ path: 'short.bin', size: 16 }],
      readVerifiedSource: async () => shortBacking,
      verifiedSourceTasks: new Map(),
      maxBytes: 64,
      readAheadEnabled: false,
    });
    const clampedEnd = await readRetainedRangeView(0, 2, 10);
    assert.deepEqual([...clampedEnd], [30, 40]);
    assert.equal(clampedEnd.buffer, shortBacking);
    const clampedPast = await readRetainedRangeView(0, 10, 4);
    assert.equal(clampedPast.byteLength, 0);
    const clampedZero = await readRetainedRangeView(0, 1, 0);
    assert.equal(clampedZero.byteLength, 0);
    const loaders = createArtifactRangeLoaders({
      shardSources: [{ path: 'short.bin', size: 16 }],
      readRange: async () => shortBacking,
      readInto: async () => 0,
      ensureVerifiedSource: async () => {},
      readRetainedRange,
      readRetainedRangeView,
    });
    await assert.rejects(loaders.loadShardRangeInto(0, 2, new Uint8Array(4)), /short read: 2 of 4/);
    releaseRetainedSources();
  }

  // 5) Audited internal GPU upload path (_assembleShardDataToGpuBuffer -> ShardCache -> streamShardRange)
  // opts into borrowRetainedView: true and uploads exact bytes directly from retained ArrayBuffer.
  {
    globalThis.GPUBufferUsage ??= {
      MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512,
    };
    const retainedBacking = rawBytes.slice().buffer;
    let sliceCalls = 0;
    const originalSlice = retainedBacking.slice.bind(retainedBacking);
    retainedBacking.slice = (...args) => {
      sliceCalls += 1;
      return originalSlice(...args);
    };
    const ctx = createArtifactStorageContext({
      manifest: {
        modelId: 'ws2f-internal-gpu-upload-optin',
        hashAlgorithm: 'sha256',
        shards: [{ filename: 's0.bin', size: 64, hash: rawHash }],
      },
      verifyHashes: true,
      retainedVerifiedBytes: 128,
      retainedReadAhead: false,
      async readRange() { return retainedBacking; },
    });
    const shardCache = new ShardCache({ maxEntries: 4 });
    shardCache.setCustomLoader(ctx.loadShard, false, {
      loadRange: ctx.loadShardRange,
      streamRange: ctx.streamShardRange,
    });

    destroyBufferPool();
    let gpuBytes = null;
    const seenBuffers = [];
    setDevice({
      features: new Set(),
      limits: { maxBufferSize: 1 << 24, maxStorageBufferBindingSize: 1 << 24 },
      lost: new Promise(() => {}),
      createBuffer: ({ size, usage }) => {
        gpuBytes = new Uint8Array(size);
        return { size, usage, destroy() {} };
      },
      createBindGroup: (descriptor) => descriptor,
      queue: {
        submit() {},
        writeBuffer(_buf, offset, data, dataOffset = 0, byteLength = data.byteLength) {
          seenBuffers.push(data.buffer);
          gpuBytes.set(new Uint8Array(data.buffer, data.byteOffset + dataOffset, byteLength), offset);
        },
        async onSubmittedWorkDone() {},
      },
    }, { platformConfig: null });
    try {
      await _assembleShardDataToGpuBuffer.call({
        _loadingConfig: { storage: { backend: { streaming: { readChunkBytes: 16 } } } },
        shardCache,
      }, { shardIndex: 0, offset: 8, size: 32 }, 'ws2f_tensor');
      assert.equal(sliceCalls, 0, 'internal GPU upload stream must not slice retained ArrayBuffer');
      assert.equal(seenBuffers.length, 2);
      assert.ok(seenBuffers.every((b) => b === retainedBacking), 'writeBuffer receives zero-copy views into retained buffer');
      assert.deepEqual([...gpuBytes.subarray(0, 32)], [...rawBytes.subarray(8, 40)]);
    } finally {
      destroyBufferPool();
      setDevice(null);
      ctx.releaseRetainedSources();
    }
  }
}
