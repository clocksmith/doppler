import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, unlinkSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { tmpdir } from 'node:os';
import { createHash } from 'node:crypto';
import { createNodeFileAccess } from '../../src/storage/node-file-access.js';

import {
  ARTIFACT_FORMAT_DIRECT_SOURCE,
  ARTIFACT_FORMAT_RDRR,
  createArtifactStorageContext,
  createHttpArtifactStorageContext,
  createNodeFileArtifactStorageContext,
  getArtifactFormat,
} from '../../src/storage/artifact-storage-context.js';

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

  // Reading ahead starts on request and skips shards that hold only vision or audio tensors.
  const span = (shard, role) => ({ shard, role });
  const mixed = { ...manifest, tensors: { image: span(0, 'vision'), first: { role: 'embedding', spans: [{ shardIndex: 1 }] },
    sound: span(2, 'audio'), last: span(3, 'matmul') } };
  reads.length = 0;
  const ahead = open({ manifest: mixed, streamRange: async function* () { throw new Error('kept bytes must serve streamed reads'); } });
  ahead.startReadAhead();
  assert.deepEqual(reads, [['shard-1.bin', 0, 64]], 'the first shard is requested before any range is');
  for await (const chunk of ahead.streamShardRange(1, 0, 64, { chunkBytes: 64 })) assert.deepEqual(chunk, stored['shard-1.bin']);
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
