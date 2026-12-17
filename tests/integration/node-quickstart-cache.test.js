import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, renameSync, rmSync } from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';

import { resolveNodeQuickstartCachedSource } from '../../src/client/runtime/node-quickstart-cache.js';
import { createNodeFileArtifactStorageContext } from '../../src/storage/artifact-storage-context.js';

function sha256Hex(bytes) {
  return createHash('sha256').update(bytes).digest('hex');
}

async function createServer(files) {
  const server = http.createServer((request, response) => {
    const pathname = new URL(request.url, 'http://localhost').pathname.replace(/^\/+/, '');
    const bytes = files.get(pathname);
    if (!bytes) {
      response.writeHead(404);
      response.end('not found');
      return;
    }
    response.writeHead(200, {
      'content-length': bytes.byteLength,
    });
    response.end(bytes);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  return {
    server,
    baseUrl: `http://127.0.0.1:${server.address().port}/`,
  };
}

const previousCacheDir = process.env.DOPPLER_QUICKSTART_CACHE_DIR;
const previousCache = process.env.DOPPLER_QUICKSTART_CACHE;
const tempRoot = mkdtempSync(path.join(os.tmpdir(), 'doppler-node-cache-'));
process.env.DOPPLER_QUICKSTART_CACHE_DIR = tempRoot;
delete process.env.DOPPLER_QUICKSTART_CACHE;

try {
  const shardBytes = Buffer.from('tiny shard payload');
  const tokenizerBytes = Buffer.from('{"version":"test"}');
  const manifest = {
    modelId: 'tiny-test-model',
    hashAlgorithm: 'sha256',
    shards: [
      {
        filename: 'shard_00000.bin',
        size: shardBytes.byteLength,
        hash: sha256Hex(shardBytes),
      },
    ],
    tokenizer: {
      type: 'bundled',
      file: 'tokenizer.json',
    },
  };
  const manifestText = JSON.stringify(manifest) + '\n';
  const files = new Map([
    ['shard_00000.bin', shardBytes],
    ['tokenizer.json', tokenizerBytes],
  ]);
  const { server, baseUrl } = await createServer(files);
  const resolved = {
    modelId: manifest.modelId,
    baseUrl,
    storageBaseUrl: baseUrl,
    storageManifest: manifest,
    trace: [
      {
        source: 'quickstart-registry',
        id: manifest.modelId,
        outcome: 'resolved',
      },
    ],
  };
  try {
    const imported = await resolveNodeQuickstartCachedSource(resolved, {
      text: manifestText,
      manifest,
    });
    assert.equal(imported.cache.state, 'imported');
    assert.ok(imported.baseUrl.startsWith('file://'));
    const storage = createNodeFileArtifactStorageContext(imported.storageBaseUrl ?? imported.baseUrl,
      imported.storageManifest ?? imported.manifest);
    assert.ok(storage, 'the runtime storage selector must consume cached file bytes after import');
    assert.equal(Buffer.from(await storage.loadShard(0)).toString(), shardBytes.toString());
    assert.ok(existsSync(path.join(tempRoot, manifest.modelId, 'manifest.json')));
    assert.equal(readFileSync(path.join(tempRoot, manifest.modelId, 'manifest.json'), 'utf8'), manifestText);
    assert.equal(
      readFileSync(path.join(tempRoot, manifest.modelId, 'shard_00000.bin')).toString(),
      shardBytes.toString()
    );
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }

  const hit = await resolveNodeQuickstartCachedSource(resolved, {
    text: manifestText,
    manifest,
  });
  assert.equal(hit.cache.state, 'hit');
  assert.ok(hit.baseUrl.startsWith('file://'));
  const storage = createNodeFileArtifactStorageContext(hit.storageBaseUrl ?? hit.baseUrl,
    hit.storageManifest ?? hit.manifest);
  assert.ok(storage, 'a cache hit must remain usable after the source server closes');
  assert.equal(Buffer.from(await storage.loadShard(0)).toString(), shardBytes.toString());

  // A model cached under the former doppler-gpu root is moved, not downloaded again.
  const legacyRoot = mkdtempSync(path.join(os.tmpdir(), 'doppler-legacy-cache-'));
  const currentRoot = mkdtempSync(path.join(os.tmpdir(), 'dopplerx-cache-'));
  renameSync(path.join(tempRoot, manifest.modelId), path.join(legacyRoot, manifest.modelId));
  process.env.DOPPLER_QUICKSTART_CACHE_DIR = currentRoot;
  process.env.DOPPLER_QUICKSTART_LEGACY_CACHE_DIR = legacyRoot;
  try {
    const adopted = await resolveNodeQuickstartCachedSource(resolved, {
      text: manifestText,
      manifest,
    });
    assert.equal(adopted.cache.state, 'hit', 'the legacy cache must be reused without a download');
    assert.equal(adopted.cache.dir, path.join(currentRoot, manifest.modelId));
    assert.ok(existsSync(path.join(currentRoot, manifest.modelId, 'shard_00000.bin')));
    assert.ok(!existsSync(path.join(legacyRoot, manifest.modelId)));
  } finally {
    delete process.env.DOPPLER_QUICKSTART_LEGACY_CACHE_DIR;
    rmSync(legacyRoot, { recursive: true, force: true });
    rmSync(currentRoot, { recursive: true, force: true });
  }

  // A server that records each request and can hold a file's bytes back.
  const requests = [];
  let release = null;
  const slow = http.createServer(async (request, response) => {
    const name = new URL(request.url, 'http://localhost').pathname.replace(/^\/+/, '');
    requests.push(name);
    response.writeHead(200, { 'content-length': files.get(name).byteLength });
    response.write(files.get(name).subarray(0, 4));
    if (release) await release;
    response.end(files.get(name).subarray(4));
  });
  await new Promise((resolve) => slow.listen(0, '127.0.0.1', resolve));
  const slowResolved = { ...resolved, baseUrl: `http://127.0.0.1:${slow.address().port}/` };
  slowResolved.storageBaseUrl = slowResolved.baseUrl;
  const coldRoot = () => {
    const root = mkdtempSync(path.join(os.tmpdir(), 'doppler-node-cache-'));
    process.env.DOPPLER_QUICKSTART_CACHE_DIR = root;
    requests.length = 0;
    return root;
  };
  try {
    // Two loads of one model into an empty cache share one download.
    const sharedRoot = coldRoot();
    const both = await Promise.all([1, 2].map(() => resolveNodeQuickstartCachedSource(slowResolved,
      { text: manifestText, manifest })));
    assert.deepEqual(both.map((result) => result.cache.state), ['imported', 'imported']);
    assert.deepEqual([...requests].sort(), ['shard_00000.bin', 'tokenizer.json']);
    assert.equal(readFileSync(path.join(sharedRoot, manifest.modelId, 'shard_00000.bin')).toString(), shardBytes.toString());
    rmSync(sharedRoot, { recursive: true, force: true });

    // Cancelling a load ends its download: it rejects at once and asks for no further file.
    const cancelledRoot = coldRoot();
    let open;
    release = new Promise((resolve) => { open = resolve; });
    const controller = new AbortController();
    const cancelled = resolveNodeQuickstartCachedSource(slowResolved, { text: manifestText, manifest },
      { signal: controller.signal });
    const waiter = resolveNodeQuickstartCachedSource(slowResolved, { text: manifestText, manifest });
    while (requests.length === 0) await new Promise((resolve) => setTimeout(resolve, 5));
    controller.abort(new Error('user cancelled'));
    await assert.rejects(cancelled, /user cancelled/);
    assert.equal(requests.length, 1, 'no file is requested after the cancel');
    // The load that was waiting on it was not cancelled, so it downloads the files itself.
    release = null;
    open();
    assert.equal((await waiter).cache.state, 'imported');
    assert.equal(readFileSync(path.join(cancelledRoot, manifest.modelId, 'shard_00000.bin')).toString(), shardBytes.toString());
    rmSync(cancelledRoot, { recursive: true, force: true });
  } finally {
    process.env.DOPPLER_QUICKSTART_CACHE_DIR = tempRoot;
    slow.closeAllConnections();
    await new Promise((resolve) => slow.close(resolve));
  }
} finally {
  if (previousCacheDir == null) {
    delete process.env.DOPPLER_QUICKSTART_CACHE_DIR;
  } else {
    process.env.DOPPLER_QUICKSTART_CACHE_DIR = previousCacheDir;
  }
  if (previousCache == null) {
    delete process.env.DOPPLER_QUICKSTART_CACHE;
  } else {
    process.env.DOPPLER_QUICKSTART_CACHE = previousCache;
  }
  rmSync(tempRoot, { recursive: true, force: true });
}

console.log('node-quickstart-cache.test: ok');
