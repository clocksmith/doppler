import {
  buildTensorBlockMerkleRoot,
  getShardInfo as getDefaultShardInfo,
  parseTensorMap,
} from '../../formats/rdrr/index.js';
import { log } from '../../debug/index.js';
import { createHasher as createBlake3Hasher, hash as blake3Hash } from '../blake3.js';
import { isRequestedRangeInsideTensor } from './index.js';
import { createSha256Hasher, sha256BytesHex } from '../../formats/sha256.js';
import { isNodeRuntime, importNodeModule } from '../runtime-env.js';

let blake3Module = null;
let hashAlgorithm = null;

async function initBlake3(requiredAlgorithm = null) {
  if (blake3Module && hashAlgorithm) return;

  try {
    blake3Module = {
      hash: blake3Hash,
      createHasher: createBlake3Hasher,
    };
    hashAlgorithm = 'blake3';
    return;
  } catch (error) {
    log.warn('ShardManager', `BLAKE3 module not available: ${error.message}`);
  }

  if (requiredAlgorithm === 'blake3') {
    throw new Error(
      'BLAKE3 required by manifest but not available. '
      + 'Install the JS blake3 module or re-convert model with SHA-256.'
    );
  }

  log.warn(
    'ShardManager',
    'BLAKE3 unavailable; falling back to SHA-256 for hash verification. '
      + 'Hashes will not match BLAKE3-based manifests.'
  );
  hashAlgorithm = 'sha256';
  blake3Module = {
    hash: async (data) => hexToBytes(await computeSHA256(data)),
    createHasher: createSha256StreamingHasher,
  };
}

export function bytesToHex(bytes) {
  return Array.from(bytes)
    .map((byte) => byte.toString(16).padStart(2, '0'))
    .join('');
}

export function getHashAlgorithm() {
  return hashAlgorithm;
}

export function hexToBytes(hex) {
  const bytes = new Uint8Array(hex.length / 2);
  for (let index = 0; index < bytes.length; index += 1) {
    bytes[index] = parseInt(hex.substring(index * 2, index * 2 + 2), 16);
  }
  return bytes;
}

export async function computeBlake3(data) {
  await initBlake3('blake3');
  const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : data;
  return bytesToHex(await blake3Module.hash(bytes));
}

export async function computeSHA256(data) {
  const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : data;
  if (!(bytes instanceof Uint8Array)) {
    throw new Error('sha256BytesHex requires a Uint8Array.');
  }
  // Complete shards already own their input bytes. WebCrypto hashes those bytes
  // without running every SHA round on the JS thread. Streaming verification
  // retains its bounded incremental implementation. Shared storage cannot be a
  // WebCrypto BufferSource, so it keeps the existing synchronous implementation.
  const subtle = globalThis.crypto?.subtle;
  if (typeof subtle?.digest === 'function' && bytes.buffer instanceof ArrayBuffer) {
    const digest = await subtle.digest('SHA-256', bytes);
    return bytesToHex(new Uint8Array(digest));
  }
  return sha256BytesHex(bytes);
}

// Largest source collected in memory so WebCrypto can hash it off the JS thread.
const MAX_COLLECTED_BYTES = 64 * 1024 * 1024;

function createSha256StreamingHasher(expectedBytes) {
  const subtle = globalThis.crypto?.subtle;
  let collected = expectedBytes > 0 && expectedBytes <= MAX_COLLECTED_BYTES && typeof subtle?.digest === 'function'
    ? new Uint8Array(expectedBytes)
    : null;
  let used = 0;
  const hasher = createSha256Hasher();
  return {
    update(data) {
      const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : data;
      if (collected && used + bytes.byteLength <= collected.byteLength) {
        collected.set(bytes, used);
        used += bytes.byteLength;
        return;
      }
      if (collected) {
        // More bytes than declared: hash what arrived incrementally instead.
        hasher.update(collected.subarray(0, used));
        collected = null;
      }
      hasher.update(bytes);
    },
    async finalize() {
      return collected
        ? new Uint8Array(await subtle.digest('SHA-256', collected.subarray(0, used)))
        : hasher.digest();
    },
  };
}

export async function computeHash(data, algorithm) {
  if (!algorithm) {
    throw new Error('computeHash requires an explicit hash algorithm.');
  }
  if (algorithm === 'sha256') return computeSHA256(data);
  if (algorithm === 'blake3') return computeBlake3(data);
  throw new Error(`Unsupported hash algorithm: ${algorithm}. Expected sha256 or blake3.`);
}

export async function createStreamingHasher(algorithm, expectedBytes = 0) {
  if (!algorithm) {
    throw new Error('createStreamingHasher requires an explicit hash algorithm.');
  }
  if (algorithm === 'sha256') {
    if (isNodeRuntime()) {
      // Verify the same bytes incrementally without running SHA rounds on the
      // JS thread. Do not retain shards or retry native failures in another backend.
      const { createHash } = await importNodeModule('node:crypto');
      const hasher = createHash('sha256');
      return {
        update(data) {
          const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : data;
          if (!(bytes instanceof Uint8Array)) throw new Error('SHA-256 update requires a Uint8Array.');
          hasher.update(bytes);
        },
        // Preserve non-destructive finalization: callers can digest again or
        // continue updating, and each returned digest owns its storage.
        async finalize() { return new Uint8Array(hasher.copy().digest()); },
      };
    }
    return createSha256StreamingHasher(expectedBytes);
  }
  if (algorithm !== 'blake3') {
    throw new Error(`Unsupported hash algorithm: ${algorithm}. Expected sha256 or blake3.`);
  }
  await initBlake3('blake3');
  return blake3Module.createHasher();
}

export function requireManifestHashAlgorithm(manifest, context) {
  const algorithm = manifest?.hashAlgorithm;
  if (!algorithm) {
    throw new Error(
      `Manifest missing hashAlgorithm for ${context}. `
      + 'Re-convert the model to include a manifest hash algorithm.'
    );
  }
  return algorithm;
}

export function createTensorIntegrityController({
  getShardInfo = getDefaultShardInfo,
  readBackendFileRange,
  loadTensorsFromStore,
}) {
  let cachedTensorMap = null;
  const verifiedTensorRootCache = new Map();

  function reset() {
    cachedTensorMap = null;
    verifiedTensorRootCache.clear();
  }

  async function loadTensorMap(manifest) {
    if (cachedTensorMap) return cachedTensorMap;
    if (manifest?.tensors && typeof manifest.tensors === 'object' && !Array.isArray(manifest.tensors)) {
      cachedTensorMap = manifest.tensors;
      return cachedTensorMap;
    }
    const tensorsJson = await loadTensorsFromStore();
    if (!tensorsJson) {
      throw new Error('Tensor integrity verification requires inline tensors or tensors.json to be present.');
    }
    cachedTensorMap = parseTensorMap(tensorsJson);
    return cachedTensorMap;
  }

  async function verifyTensorRoot(manifest, tensorId) {
    const roots = manifest?.integrityExtensions?.blockMerkle?.roots;
    if (!roots || typeof roots !== 'object' || Array.isArray(roots)) {
      throw new Error('Manifest is missing integrityExtensions.blockMerkle for tensor integrity verification.');
    }
    const normalizedTensorId = typeof tensorId === 'string' ? tensorId.trim() : '';
    if (!normalizedTensorId) {
      throw new Error('Tensor integrity verification requires a non-empty tensorId.');
    }
    const expectedRoot = roots[normalizedTensorId];
    if (typeof expectedRoot !== 'string' || !expectedRoot.trim()) {
      throw new Error(`Manifest is missing a block Merkle root for tensor "${normalizedTensorId}".`);
    }

    const tensorMap = await loadTensorMap(manifest);
    const location = tensorMap?.[normalizedTensorId];
    if (!location || typeof location !== 'object') {
      throw new Error(`Tensor "${normalizedTensorId}" is missing from the tensor map.`);
    }

    const cacheKey = `${normalizedTensorId}:${expectedRoot}`;
    if (verifiedTensorRootCache.get(cacheKey) !== true) {
      const built = await buildTensorBlockMerkleRoot(normalizedTensorId, location, {
        blockSize: manifest?.integrityExtensions?.blockMerkle?.blockSize,
        async readShardRange(shardIndex, offset, length) {
          const shardInfo = getShardInfo(shardIndex);
          if (!shardInfo) {
            throw new Error(`Invalid shard index during tensor integrity verification: ${shardIndex}`);
          }
          return readBackendFileRange(shardInfo.filename, offset, length);
        },
      });
      if (built.root !== expectedRoot) {
        throw new Error(
          `Tensor integrity mismatch for "${normalizedTensorId}": expected ${expectedRoot}, got ${built.root}.`
        );
      }
      verifiedTensorRootCache.set(cacheKey, true);
    }
    return { tensorId: normalizedTensorId, location, expectedRoot };
  }

  async function verifyTensorRange(manifest, shardIndex, offset, length, tensorId) {
    const verified = await verifyTensorRoot(manifest, tensorId);
    if (!isRequestedRangeInsideTensor(verified.location, shardIndex, offset, length)) {
      throw new Error(
        `Requested shard range ${shardIndex}:${offset}+${length ?? 'all'} is outside tensor "${verified.tensorId}".`
      );
    }
  }

  return Object.freeze({ reset, verifyTensorRoot, verifyTensorRange });
}
