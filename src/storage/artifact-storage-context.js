import { createArtifactRangeLoaders, createRetainedSources, createStorageTelemetry, listReadAheadShards, listUnreadableShards } from './artifact-range-loaders.js';
import { WORKER_POOL_CANCELED_CODE, WORKER_POOL_UNAVAILABLE_CODE, createHttpVerifiedShardWorkerBridge, resolveHttpShardUrl } from './http-verified-shard-worker-pool.js';
import { createNodeFileAccess } from './node-file-access.js';
import { createNodeStatVerification } from './node-stat-verification.js';
import {
  DIRECT_SOURCE_RUNTIME_MODE,
  normalizePositiveInteger,
} from '../formats/source-runtime.js';
import { createSourceStorageContext } from './source-storage-context.js';
import { computeHash, createStreamingHasher } from './shard-manager.js';
import { createOpfsStore } from './backends/opfs-store.js';
import { normalizeModelId } from './normalize-model-id.js';
import { isNodeRuntime, importNodeModule } from '../storage/runtime-env.js';
import { toArrayBuffer, toUint8Array } from '../formats/array-buffer.js';
import { resolveShardRetainedReadAhead, resolveShardVerificationBufferBytes } from "../config/schema/runtime/loading.schema.js";
import { bytesToHex } from '../formats/hex.js';
import { trimmedText } from '../formats/require-value.js';

export const ARTIFACT_FORMAT_RDRR = 'rdrr';
export const ARTIFACT_FORMAT_DIRECT_SOURCE = 'direct-source';

const SOURCE_VERIFY_CHUNK_BYTES = 4 * 1024 * 1024;

function normalizeArtifactPath(value) {
  return trimmedText(value).replace(/\\/g, '/').replace(/^\/+/, '');
}

function normalizeHashAlgorithm(value) {
  const normalized = trimmedText(value).toLowerCase();
  return normalized === 'blake3' ? 'blake3' : 'sha256';
}

function normalizeHashString(value, label) {
  if (value == null) {
    return null;
  }
  const normalized = trimmedText(value).toLowerCase();
  if (!normalized) {
    return null;
  }
  if (!/^[a-f0-9]{64}$/.test(normalized)) {
    throw new Error(`${label} must be a 64-character lowercase hex digest.`);
  }
  return normalized;
}

function normalizeOptionalPositiveInteger(value, fallback = 0) {
  if (value == null) return fallback;
  const parsed = Number(value);
  if (!Number.isFinite(parsed) || parsed < 0) return fallback;
  return Math.floor(parsed);
}

function createHttpArtifactFetchError(error, url, offset = null, length = null) {
  const message = error?.message || String(error);
  const range = Number.isFinite(offset) && Number.isFinite(length)
    ? ` offset=${Math.floor(offset)} length=${Math.floor(length)}`
    : '';
  const wrapped = new Error(
    `HTTP artifact fetch failed for ${url}${range}: ${message}`,
    error instanceof Error ? { cause: error } : undefined
  );
  wrapped.name = error?.name || 'Error';
  if (error?.code !== undefined) {
    wrapped.code = error.code;
  }
  wrapped.details = {
    ...(error?.details && typeof error.details === 'object' ? error.details : {}),
    artifactUrl: url,
    offset: Number.isFinite(offset) ? Math.floor(offset) : null,
    length: Number.isFinite(length) ? Math.floor(length) : null,
  };
  return wrapped;
}

function getSourceRuntimeMetadata(manifest) {
  const metadata = manifest?.metadata?.sourceRuntime;
  if (!metadata || typeof metadata !== 'object') {
    return null;
  }
  const mode = trimmedText(metadata.mode).toLowerCase();
  if (mode !== DIRECT_SOURCE_RUNTIME_MODE) {
    return null;
  }
  const sourceKind = trimmedText(metadata.sourceKind).toLowerCase() || null;
  return {
    mode,
    sourceKind,
  };
}

export function getArtifactFormat(manifest) {
  const sourceRuntime = getSourceRuntimeMetadata(manifest);
  if (sourceRuntime) {
    if (sourceRuntime.sourceKind === ARTIFACT_FORMAT_RDRR) {
      return ARTIFACT_FORMAT_RDRR;
    }
    return ARTIFACT_FORMAT_DIRECT_SOURCE;
  }
  if (Array.isArray(manifest?.shards) && manifest.shards.length > 0) {
    return ARTIFACT_FORMAT_RDRR;
  }
  return null;
}

function resolveManifestTokenizerPaths(manifest) {
  const tokenizer = manifest?.tokenizer;
  if (!tokenizer || typeof tokenizer !== 'object') {
    return {
      jsonPath: null,
      modelPath: null,
    };
  }
  const tokenizerType = trimmedText(tokenizer.type).toLowerCase();
  const bundledTokenizerPath = normalizeArtifactPath(tokenizer.file);
  const sentencepieceModelPath = normalizeArtifactPath(tokenizer.sentencepieceModel);
  return {
    jsonPath: (
      (tokenizerType === 'bundled' || tokenizerType === 'huggingface')
      && bundledTokenizerPath
    ) ? bundledTokenizerPath : null,
    modelPath: sentencepieceModelPath || (tokenizerType === 'sentencepiece' ? 'tokenizer.model' : null),
  };
}

export function buildRDRRShardSources(manifest) {
  const shards = Array.isArray(manifest?.shards) ? manifest.shards : [];
  if (shards.length === 0) {
    throw new Error(
      `Artifact "${manifest?.modelId ?? 'unknown'}" is missing shards; ` +
      're-convert or provide a valid manifest.'
    );
  }
  const manifestHashAlgorithm = normalizeHashAlgorithm(manifest?.hashAlgorithm);
  return shards.map((shard, index) => {
    const path = normalizeArtifactPath(shard?.filename);
    if (!path) {
      throw new Error(`Artifact shard ${index} is missing filename.`);
    }
    return {
      index,
      path,
      size: normalizePositiveInteger(shard?.size, `artifact shard size (${path})`),
      hash: normalizeHashString(shard?.hash, `artifact shard hash (${path})`),
      hashAlgorithm: normalizeHashAlgorithm(shard?.hashAlgorithm ?? manifestHashAlgorithm),
    };
  });
}

function createPathBackedStorageContext(options) {
  const shardSources = Array.isArray(options?.shardSources) ? options.shardSources : [];
  if (shardSources.length === 0) {
    throw new Error('artifact storage context: shardSources[] is required.');
  }

  const readRange = options?.readRange;
  if (typeof readRange !== 'function') {
    throw new Error('artifact storage context: readRange(path, offset, length) is required.');
  }
  const readInto = typeof options?.readInto === 'function' ? options.readInto : null;

  const streamRange = typeof options?.streamRange === 'function'
    ? options.streamRange
    : null;
  const readText = typeof options?.readText === 'function'
    ? options.readText
    : null;
  const readBinary = typeof options?.readBinary === 'function'
    ? options.readBinary
    : null;
  const tokenizerJsonPath = options?.tokenizerJsonPath ?? null;
  const tokenizerModelPath = options?.tokenizerModelPath ?? null;
  const tensorsJsonPath = options?.tensorsJsonPath ?? null;
  const verifyHashes = options?.verifyHashes === true;
  const hashesTrusted = options?.hashesTrusted === true;
  const isSourceVerified = typeof options?.isSourceVerified === 'function' ? options.isSourceVerified : null;
  const markSourceVerified = typeof options?.markSourceVerified === 'function' ? options.markSourceVerified : null;
  const verificationBufferBytes = resolveShardVerificationBufferBytes(options?.verificationBufferBytes);

  const descriptorByPath = new Map(shardSources.map((entry) => [entry.path, entry]));
  const verifiedSourceTasks = new Map();
  let bufferedVerificationTail = Promise.resolve();
  const telemetry = options?.telemetry ?? createStorageTelemetry();
  const { logicalCounters: lc, logicalGauges: lg } = telemetry;
  const preflightReadRange = typeof options?.preflightReadRange === 'function' ? options.preflightReadRange : readRange;
  const readVerifiedSourceWorker = typeof options?.readVerifiedSourceWorker === 'function' ? options.readVerifiedSourceWorker : null;
  const onMarkDemanded = typeof options?.onMarkDemanded === 'function' ? options.onMarkDemanded : null;
  const onReleaseRetained = typeof options?.onReleaseRetained === 'function' ? options.onReleaseRetained : null;
  const pendingRetainedOps = new Map();
  function requireSourceHash(descriptor) {
    const expectedHash = normalizeHashString(descriptor.hash, `artifact shard hash (${descriptor.path})`);
    if (!expectedHash) throw new Error(`Artifact shard "${descriptor.path}" is missing a hash digest.`);
    return expectedHash;
  }
  async function readVerifiedSource(descriptor, bucket = 'retained', origin = 'demand') {
    const expectedHash = requireSourceHash(descriptor);
    const prefix = bucket === 'loadShard' ? 'loadShardDirectVerify' : bucket === 'buffered' ? 'bufferedVerifyRead' : 'retainedVerifyRead';
    lc[`${prefix}Count`] += 1; lc[`${prefix}Bytes`] += descriptor.size; lg.pendingOps += 1;
    let opDone = false;
    const finishOp = () => { if (!opDone) { opDone = true; lg.pendingOps = Math.max(0, lg.pendingOps - 1); } };
    if (bucket === 'retained') pendingRetainedOps.set(descriptor.path, finishOp);
    try {
      if (bucket === 'retained' && readVerifiedSourceWorker && descriptor.hashAlgorithm === 'sha256') {
        const workerTask = readVerifiedSourceWorker(descriptor, expectedHash, origin);
        if (workerTask) {
          try {
            const bytes = toArrayBuffer(await workerTask, `workerReadVerified(${descriptor.path})`);
            if (bytes.byteLength !== descriptor.size) throw new Error(`Artifact shard short read for verification (${descriptor.path}): expected=${descriptor.size}, got=${bytes.byteLength}.`);
            await markSourceVerified?.(descriptor.path, expectedHash, descriptor.size);
            return bytes;
          } catch (error) {
            if (error?.code === WORKER_POOL_UNAVAILABLE_CODE) telemetry.httpHooks?.onWorkerFallback?.(); else throw error;
          }
        }
      }
      const bytes = toArrayBuffer(await readRange(descriptor.path, 0, descriptor.size), `readRange(${descriptor.path})`);
      if (bytes.byteLength !== descriptor.size) throw new Error(`Artifact shard short read for verification (${descriptor.path}): expected=${descriptor.size}, got=${bytes.byteLength}.`);
      const computedHash = await computeHash(bytes, descriptor.hashAlgorithm);
      if (computedHash !== expectedHash) throw new Error(`Artifact shard hash mismatch for ${descriptor.path}. Expected ${expectedHash}, got ${computedHash}.`);
      await markSourceVerified?.(descriptor.path, expectedHash, descriptor.size);
      return bytes;
    } catch (error) { if (error?.code !== WORKER_POOL_CANCELED_CODE) lc.failedVerifyCount += 1; throw error; }
    finally { if (pendingRetainedOps.get(descriptor.path) === finishOp) pendingRetainedOps.delete(descriptor.path); finishOp(); }
  }

  async function ensureVerifiedSource(sourcePath) {
    if (!verifyHashes || hashesTrusted) {
      return;
    }
    let task = verifiedSourceTasks.get(sourcePath);
    if (!task) {
      task = (async () => {
        const descriptor = descriptorByPath.get(sourcePath);
        if (!descriptor) {
          throw new Error(`Missing artifact shard descriptor for ${sourcePath}.`);
        }
        const expectedHash = requireSourceHash(descriptor);
        if (isSourceVerified && await isSourceVerified(sourcePath, expectedHash, descriptor.size)) {
          return;
        }
        if (verificationBufferBytes > 0 && descriptor.size <= verificationBufferBytes) {
          // Serialize the optional workspace, independently of caller concurrency.
          // The promise resolves without retaining the verified source buffer.
          const verification = bufferedVerificationTail.then(async () => {
            await readVerifiedSource(descriptor, 'buffered');
          });
          bufferedVerificationTail = verification.then(() => {}, () => {});
          await verification;
          return;
        }
        const totalBytes = normalizePositiveInteger(descriptor.size, `artifact shard size (${sourcePath})`);
        lc.streamVerifyCount += 1;
        lg.pendingOps += 1;
        try {
          const hasher = await createStreamingHasher(descriptor.hashAlgorithm);
          if (streamRange) {
            for await (const chunk of streamRange(sourcePath, 0, totalBytes, { chunkBytes: SOURCE_VERIFY_CHUNK_BYTES })) {
              const bytes = toUint8Array(chunk, `streamRange(${sourcePath})`);
              lc.streamVerifyBytes += bytes.byteLength;
              hasher.update(bytes);
            }
          } else {
            let produced = 0;
            while (produced < totalBytes) {
              const nextLength = Math.min(SOURCE_VERIFY_CHUNK_BYTES, totalBytes - produced);
              const payload = await readRange(sourcePath, produced, nextLength);
              const bytes = toUint8Array(payload, `readRange(${sourcePath})`);
              if (bytes.byteLength <= 0) {
                break;
              }
              produced += bytes.byteLength;
              lc.streamVerifyBytes += bytes.byteLength;
              hasher.update(bytes);
            }
            if (produced !== totalBytes) {
              throw new Error(
                `Artifact shard short read for verification (${sourcePath}): ` +
                `expected=${totalBytes}, got=${produced}.`
              );
            }
          }
          const computedHash = bytesToHex(await hasher.finalize());
          if (computedHash !== expectedHash) {
            throw new Error(
              `Artifact shard hash mismatch for ${sourcePath}. ` +
              `Expected ${expectedHash}, got ${computedHash}.`
            );
          }
          await markSourceVerified?.(sourcePath, expectedHash, descriptor.size);
        } catch (error) {
          lc.failedVerifyCount += 1;
          throw error;
        } finally {
          lg.pendingOps = Math.max(0, lg.pendingOps - 1);
        }
      })();
      verifiedSourceTasks.set(sourcePath, task);
      task.catch(() => {
        if (verifiedSourceTasks.get(sourcePath) === task) {
          verifiedSourceTasks.delete(sourcePath);
        }
      });
    }
    await task;
  }

  const { readRetainedRange, readRetainedRangeView, releaseRetainedSources, startReadAhead } = createRetainedSources({
    shardSources, readVerifiedSource: (descriptor, origin = 'demand') => readVerifiedSource(descriptor, 'retained', origin),
    verifiedSourceTasks, readAhead: options?.readAhead, readAheadEnabled: resolveShardRetainedReadAhead(options?.retainedReadAhead), telemetry,
    onMarkDemanded, onRelease: onReleaseRetained ? () => {
      const canceled = onReleaseRetained();
      if (Array.isArray(canceled)) for (const p of canceled) { pendingRetainedOps.get(p)?.(); pendingRetainedOps.delete(p); }
      return canceled;
    } : null,
    maxBytes: verifyHashes && !hashesTrusted ? normalizeOptionalPositiveInteger(options?.retainedVerifiedBytes) : 0,
  });
  const { loadShardRange, loadShardRangeInto, streamShardRange } = createArtifactRangeLoaders({
    shardSources, readRange, readInto, streamRange, ensureVerifiedSource, readRetainedRange, readRetainedRangeView,
    telemetry, defaultStreamChunkBytes: SOURCE_VERIFY_CHUNK_BYTES,
  });

  const loadShard = async (index) => {
    const descriptor = shardSources[index];
    if (!descriptor) {
      throw new Error(`Artifact shard index out of bounds: ${index}`);
    }
    if (verifyHashes && !hashesTrusted) {
      // A complete read already needs this buffer. Verify the bytes returned to
      // the caller instead of streaming a separate copy and then fetching again.
      // Range reads keep their bounded streaming verification path.
      return readVerifiedSource(descriptor, 'loadShard');
    }
    return loadShardRange(index, 0, descriptor.size);
  };

  const preflight = async () => {
    const failures = await listUnreadableShards(shardSources, preflightReadRange, telemetry);
    if (readText && tokenizerJsonPath) {
      try {
        await readText(tokenizerJsonPath);
      } catch (error) {
        failures.push(`${tokenizerJsonPath}: ${error.message}`);
      }
    }
    if (readBinary && tokenizerModelPath) {
      try {
        await readBinary(tokenizerModelPath);
      } catch (error) {
        failures.push(`${tokenizerModelPath}: ${error.message}`);
      }
    }
    if (readText && tensorsJsonPath) {
      try {
        await readText(tensorsJsonPath);
      } catch (error) {
        failures.push(`${tensorsJsonPath}: ${error.message}`);
      }
    }
    if (failures.length > 0) {
      throw new Error(`Artifact contract preflight failed: ${failures.join('; ')}`);
    }
  };

  return {
    preflight,
    startReadAhead,
    releaseRetainedSources,
    getStorageTelemetry: () => telemetry.getSnapshot(),
    loadShard,
    loadShardRange,
    loadShardRangeInto,
    streamShardRange,
    loadTokenizerJson: readText && tokenizerJsonPath
      ? async () => {
        const payload = await readText(tokenizerJsonPath);
        if (payload == null) return null;
        if (typeof payload === 'string') {
          return JSON.parse(payload);
        }
        if (typeof payload === 'object') {
          return payload;
        }
        throw new Error('artifact storage context: tokenizer JSON must load as string or object.');
      }
      : null,
    loadTokenizerModel: readBinary && tokenizerModelPath
      ? async (pathHint = null) => {
        const selectedPath = normalizeArtifactPath(pathHint) || tokenizerModelPath;
        const payload = await readBinary(selectedPath);
        return payload == null ? null : toArrayBuffer(payload, `readBinary(${selectedPath})`);
      }
      : null,
    loadTensorsJson: readText && tensorsJsonPath
      ? async () => {
        const payload = await readText(tensorsJsonPath);
        return payload == null ? null : payload;
      }
      : null,
    loadAuxiliaryFile: readBinary
      ? async (targetPath) => {
        const selectedPath = normalizeArtifactPath(targetPath);
        if (!selectedPath) {
          throw new Error('artifact storage context: loadAuxiliaryFile(path) requires a non-empty path.');
        }
        const payload = await readBinary(selectedPath);
        return payload == null ? null : toArrayBuffer(payload, `readBinary(${selectedPath})`);
      }
      : null,
    verifyHashes,
    hashesTrusted,
    close: async () => {
      releaseRetainedSources();
      if (typeof options?.close === 'function') await options.close();
    },
  };
}

export function createArtifactStorageContext(options = {}) {
  const manifest = options?.manifest;
  if (!manifest || typeof manifest !== 'object') {
    throw new Error('artifact storage context: manifest is required.');
  }

  const format = getArtifactFormat(manifest);
  if (!format) {
    throw new Error(
      `Unsupported artifact manifest for "${manifest?.modelId ?? 'unknown'}". ` +
      'Expected an RDRR or direct-source artifact manifest.'
    );
  }

  const expectedFormat = options?.expectedFormat ?? null;
  if (expectedFormat && format !== expectedFormat) {
    throw new Error(
      `artifact storage context: expected format "${expectedFormat}", got "${format}".`
    );
  }

  if (format === ARTIFACT_FORMAT_DIRECT_SOURCE) {
    if (resolveShardVerificationBufferBytes(options.verificationBufferBytes) > 0) {
      throw new Error('verificationBufferBytes is supported only for RDRR shards; direct-source files require streaming verification.');
    }
    return createSourceStorageContext(options);
  }

  const tokenizerPaths = resolveManifestTokenizerPaths(manifest);
  return createPathBackedStorageContext({
    shardSources: buildRDRRShardSources(manifest),
    readRange: options.readRange,
    readInto: options.readInto,
    streamRange: options.streamRange,
    readText: options.readText,
    readBinary: options.readBinary,
    close: options.close,
    tokenizerJsonPath: options.tokenizerJsonPath ?? tokenizerPaths.jsonPath,
    tokenizerModelPath: options.tokenizerModelPath ?? tokenizerPaths.modelPath,
    tensorsJsonPath: normalizeArtifactPath(manifest.tensorsFile),
    verifyHashes: options.verifyHashes === true,
    hashesTrusted: options.hashesTrusted === true,
    verificationBufferBytes: options.verificationBufferBytes,
    retainedVerifiedBytes: options.retainedVerifiedBytes, retainedReadAhead: resolveShardRetainedReadAhead(options.retainedReadAhead),
    readAhead: listReadAheadShards(manifest.tensors),
    telemetry: options.telemetry ?? null,
    preflightReadRange: options.preflightReadRange ?? null,
    readVerifiedSourceWorker: options.readVerifiedSourceWorker ?? null,
    onMarkDemanded: options.onMarkDemanded ?? null,
    onReleaseRetained: options.onReleaseRetained ?? null,
  });
}

export async function createOpfsArtifactStorageContext(modelId, manifest, options = {}) {
  const normalizedModelId = normalizeModelId(modelId);
  const opfsRootDir = trimmedText(options.opfsRootDir);
  if (!opfsRootDir) {
    throw new Error('OPFS artifact storage context requires opfsRootDir.');
  }
  const maxConcurrentHandles = normalizePositiveInteger(
    options.maxConcurrentHandles,
    'OPFS artifact storage context maxConcurrentHandles'
  );
  if (maxConcurrentHandles < 1) {
    throw new Error('OPFS artifact storage context maxConcurrentHandles must be at least 1.');
  }
  const store = createOpfsStore({
    opfsRootDir,
    useSyncAccessHandle: options.useSyncAccessHandle === true,
    maxConcurrentHandles,
  });
  await store.init();
  await store.openModel(normalizedModelId, { create: false });
  return createArtifactStorageContext({
    manifest,
    readRange: (path, offset, length) => store.readFileRange(path, offset, length),
    streamRange: (path, offset, length, streamOptions) => (
      store.readFileRangeStream(path, offset, length, streamOptions)
    ),
    readText: (path) => store.readText(path),
    readBinary: (path) => store.readFile(path),
    close: () => store.cleanup(),
    verifyHashes: options.verifyHashes === true,
    hashesTrusted: options.hashesTrusted === true,
    retainedVerifiedBytes: options.retainedVerifiedBytes, retainedReadAhead: resolveShardRetainedReadAhead(options.retainedReadAhead),
  });
}

function normalizeBaseUrl(baseUrl) {
  return typeof baseUrl === 'string' && baseUrl.trim().length > 0 ? baseUrl.replace(/\/$/, '') : null;
}
function isFileUrlBaseUrl(baseUrl) {
  if (typeof baseUrl !== 'string' || !baseUrl) return false;
  try { return new URL(baseUrl).protocol === 'file:'; } catch { return false; }
}
function isNodeFilesystemPathBaseUrl(baseUrl) {
  return typeof baseUrl === 'string' && Boolean(baseUrl) && !isFileUrlBaseUrl(baseUrl)
    && (baseUrl.startsWith('/') || /^[a-zA-Z]:[\\/]/.test(baseUrl));
}

async function resolveArtifactFileReference(root, relativePath) {
  const normalizedPath = normalizeArtifactPath(relativePath);
  if (!normalizedPath) {
    throw new Error('Artifact file path is required.');
  }
  if (isFileUrlBaseUrl(root)) {
    return new URL(normalizedPath, `${root}/`);
  }
  if (isNodeFilesystemPathBaseUrl(root)) {
    const path = await importNodeModule('node:path');
    return path.join(root, normalizedPath);
  }
  throw new Error(`Unsupported local artifact root "${root}".`);
}

// Node file and HTTP contexts verify shard digests unless the caller passes
// verifyHashes: false explicitly. Hash verification is a loading policy owned by
// runtime.loading.shardCache.verifyHashes; a context created without that
// decision must not relax it on the loader's behalf.
function resolveContextVerifyHashes(options) {
  return options?.verifyHashes !== false;
}

export function createNodeFileArtifactStorageContext(baseUrl, manifest, options = {}) {
  const root = normalizeBaseUrl(baseUrl);
  if (
    !root
    || !manifest
    || !isNodeRuntime()
    || (!isFileUrlBaseUrl(root) && !isNodeFilesystemPathBaseUrl(root))
  ) {
    return null;
  }

  const fileAccess = createNodeFileAccess();

  try {
    const readRange = async (relativePath, offset = 0, length = null) => {
      const fileRef = await resolveArtifactFileReference(root, relativePath);
      return fileAccess.readRange(fileRef, offset, length);
    };
    const streamRange = async function* (relativePath, offset = 0, length = null, options = {}) {
      if (!Number.isFinite(offset) || !Number.isFinite(length) || length <= 0) {
        return;
      }
      const fileRef = await resolveArtifactFileReference(root, relativePath);
      const { createReadStream } = await importNodeModule('node:fs');
      const fileSize = await fileAccess.getSize(fileRef);
      const start = Math.max(0, Math.floor(offset));
      const end = Math.min(fileSize, start + Math.floor(length));
      if (end <= start) {
        return;
      }
      const chunkBytesRaw = Number(options?.chunkBytes);
      const highWaterMark = Number.isFinite(chunkBytesRaw) && chunkBytesRaw > 0
        ? Math.floor(chunkBytesRaw)
        : SOURCE_VERIFY_CHUNK_BYTES;
      const stream = createReadStream(fileRef, {
        start,
        end: end - 1,
        highWaterMark,
      });
      for await (const chunk of stream) {
        yield chunk;
      }
    };
    const readText = async (relativePath) => {
      const fileRef = await resolveArtifactFileReference(root, relativePath);
      const fs = await importNodeModule('node:fs/promises');
      return fs.readFile(fileRef, 'utf8');
    };
    const readBinary = async (relativePath) => {
      const fileRef = await resolveArtifactFileReference(root, relativePath);
      const fs = await importNodeModule('node:fs/promises');
      return fs.readFile(fileRef);
    };
    const { isSourceVerified, markSourceVerified } = createNodeStatVerification(
      (relativePath) => resolveArtifactFileReference(root, relativePath),
    );

    return createArtifactStorageContext({
      manifest,
      readRange,
      streamRange,
      readText,
      readBinary,
      close: fileAccess.close,
      verifyHashes: resolveContextVerifyHashes(options),
      isSourceVerified,
      markSourceVerified,
      verificationBufferBytes: options.verificationBufferBytes,
      retainedVerifiedBytes: options.retainedVerifiedBytes, retainedReadAhead: resolveShardRetainedReadAhead(options.retainedReadAhead),
    });
  } catch (error) {
    fileAccess.close().catch(() => {});
    throw error;
  }
}

async function fetchBytes(url, offset = null, length = null, httpHooks = null, isPreflight = false) {
  const headers = {};
  const hasRange = Number.isFinite(offset) && Number.isFinite(length) && length > 0;
  let start = null;
  let requestedLength = null;
  if (Number.isFinite(offset) && Number.isFinite(length) && length > 0) {
    start = Math.max(0, Math.floor(offset));
    requestedLength = Math.max(0, Math.floor(length));
    const end = start + Math.max(0, Math.floor(length)) - 1;
    headers.Range = `bytes=${start}-${end}`;
  }
  httpHooks?.onStart(requestedLength ?? 0, isPreflight);
  let completed = false;
  try {
    const response = await fetch(url, { headers, cache: 'no-store' });
    if (!response.ok) {
      throw new Error(`Failed to fetch ${url}: ${response.status}`);
    }
    const bytes = new Uint8Array(await response.arrayBuffer());
    httpHooks?.onComplete(response.status, hasRange, bytes.byteLength);
    completed = true;
    if (hasRange && response.status !== 206 && bytes.byteLength > requestedLength) {
      const end = start + requestedLength;
      if (bytes.byteLength < end) {
        throw new Error(
          `Range response for ${url} ignored offset and was too small: ` +
          `offset=${start}, expectedEnd=${end}, got=${bytes.byteLength}`
        );
      }
      return bytes.slice(start, end);
    }
    return bytes;
  } catch (error) {
    if (!completed) httpHooks?.onError();
    throw createHttpArtifactFetchError(error, url, offset, length);
  }
}

function createHttpRangeBlockCache(options = {}, httpHooks = null) {
  const blockBytes = normalizeOptionalPositiveInteger(options.rangeCacheBlockBytes);
  const maxBytes = normalizeOptionalPositiveInteger(options.rangeCacheMaxBytes);
  const minBytes = normalizeOptionalPositiveInteger(options.rangeCacheMinBytes);
  if (blockBytes <= 0 || maxBytes <= 0) {
    return null;
  }

  const cache = new Map();
  const pending = new Map();
  let residentBytes = 0;

  const readCachedBlock = async (url, blockStart, blockLength, isPreflight) => {
    const key = `${url}\n${blockStart}`;
    const cached = cache.get(key);
    if (cached) {
      cache.delete(key);
      cache.set(key, cached);
      return cached;
    }

    let task = pending.get(key);
    if (!task) {
      task = (async () => {
        const bytes = await fetchBytes(url, blockStart, blockLength, httpHooks, isPreflight);
        if (bytes.byteLength < blockLength) {
          throw new Error(
            `HTTP range block short read for ${url}: ` +
            `offset=${blockStart}, expected=${blockLength}, got=${bytes.byteLength}`
          );
        }
        if (bytes.byteLength <= maxBytes) {
          while (residentBytes + bytes.byteLength > maxBytes && cache.size > 0) {
            const [oldestKey, oldestBytes] = cache.entries().next().value;
            cache.delete(oldestKey);
            residentBytes -= oldestBytes.byteLength;
          }
          if (residentBytes + bytes.byteLength <= maxBytes) {
            cache.set(key, bytes);
            residentBytes += bytes.byteLength;
          }
        }
        return bytes;
      })();
      pending.set(key, task);
      task.then(
        () => pending.delete(key),
        () => pending.delete(key)
      );
    }
    return task;
  };

  return async function readRange(url, fileSize, offset = 0, length = null, isPreflight = false) {
    if (
      !Number.isFinite(fileSize)
      || !Number.isFinite(offset)
      || !Number.isFinite(length)
      || length < minBytes
    ) {
      return fetchBytes(url, offset, length, httpHooks, isPreflight);
    }

    const start = Math.max(0, Math.floor(offset));
    const available = Math.max(0, Math.floor(fileSize) - start);
    const requested = Math.min(available, Math.max(0, Math.floor(length)));
    if (requested <= 0) {
      return new Uint8Array(0);
    }

    const end = start + requested;
    const chunks = [];
    let total = 0;
    let cursor = start;
    while (cursor < end) {
      const blockStart = Math.floor(cursor / blockBytes) * blockBytes;
      const blockLength = Math.min(blockBytes, Math.max(0, Math.floor(fileSize) - blockStart));
      const block = await readCachedBlock(url, blockStart, blockLength, isPreflight);
      const blockOffset = cursor - blockStart;
      const take = Math.min(block.byteLength - blockOffset, end - cursor);
      if (take <= 0) {
        throw new Error(
          `HTTP range block could not satisfy ${url}: offset=${cursor}, blockStart=${blockStart}`
        );
      }
      if (total === 0 && start === blockStart && take === requested && take === block.byteLength) {
        return block;
      }
      chunks.push(block.subarray(blockOffset, blockOffset + take));
      total += take;
      cursor += take;
    }

    const out = new Uint8Array(total);
    let writeOffset = 0;
    for (const chunk of chunks) {
      out.set(chunk, writeOffset);
      writeOffset += chunk.byteLength;
    }
    return out;
  };
}

export function createHttpArtifactStorageContext(baseUrl, manifest, options = {}) {
  const root = normalizeBaseUrl(baseUrl);
  if (!root || !manifest) return null;
  const shardSizeByPath = new Map(
    (Array.isArray(manifest.shards) ? manifest.shards : [])
      .map((shard) => [normalizeArtifactPath(shard?.filename), normalizeOptionalPositiveInteger(shard?.size, 0)])
      .filter(([filename, size]) => filename && size >= 0)
  );
  const blockBytes = normalizeOptionalPositiveInteger(options.rangeCacheBlockBytes);
  const maxBytes = normalizeOptionalPositiveInteger(options.rangeCacheMaxBytes);
  const minBytes = normalizeOptionalPositiveInteger(options.rangeCacheMinBytes);
  const telemetry = createStorageTelemetry({
    httpTransport: { rangeBlockCache: { enabled: blockBytes > 0 && maxBytes > 0, blockBytes, maxBytes, minBytes } },
  });
  const readRangeWithCache = createHttpRangeBlockCache(options, telemetry.httpHooks);
  const verifyHashes = resolveContextVerifyHashes(options);
  const workerBridge = createHttpVerifiedShardWorkerBridge({
    root,
    enabled: verifyHashes && !readRangeWithCache && normalizeOptionalPositiveInteger(options.retainedVerifiedBytes) > 0 && getArtifactFormat(manifest) === ARTIFACT_FORMAT_RDRR,
    httpHooks: telemetry.httpHooks, maxWorkers: options.workerMaxCount, spawn: options.workerSpawn,
  });
  const readShard = async (relativePath, offset = 0, length = null, isPreflight = false) => {
    const filename = normalizeArtifactPath(relativePath);
    if (!filename) throw new Error('Artifact file path is required.');
    const url = resolveHttpShardUrl(root, filename);
    return readRangeWithCache
      ? readRangeWithCache(url, shardSizeByPath.get(filename) ?? null, offset, length, isPreflight)
      : fetchBytes(url, offset, length, telemetry.httpHooks, isPreflight);
  };
  const readRange = (relativePath, offset = 0, length = null) => readShard(relativePath, offset, length, false);
  const preflightReadRange = (relativePath, offset = 0, length = null) => readShard(relativePath, offset, length, true);
  const readText = async (relativePath) => {
    const filename = normalizeArtifactPath(relativePath);
    if (!filename) return null;
    const url = resolveHttpShardUrl(root, filename);
    try {
      const response = await fetch(url, { cache: 'no-store' });
      if (!response.ok) throw new Error(`Failed to fetch ${filename} from ${root}: ${response.status}`);
      return response.text();
    } catch (error) { throw createHttpArtifactFetchError(error, url); }
  };
  const readBinary = async (relativePath) => {
    const filename = normalizeArtifactPath(relativePath);
    if (!filename) throw new Error('Artifact binary asset path is required.');
    return fetchBytes(resolveHttpShardUrl(root, filename));
  };
  return createArtifactStorageContext({
    manifest, readRange, preflightReadRange, telemetry, readText, readBinary, ...workerBridge, verifyHashes,
    verificationBufferBytes: options.verificationBufferBytes,
    retainedVerifiedBytes: options.retainedVerifiedBytes, retainedReadAhead: resolveShardRetainedReadAhead(options.retainedReadAhead),
  });
}
