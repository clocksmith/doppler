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
