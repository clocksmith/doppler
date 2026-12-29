import { normalizePositiveInteger } from '../formats/source-runtime.js';
import { toArrayBuffer } from '../formats/array-buffer.js';

const PREFLIGHT_CONCURRENCY = 6;

/** Shards a text load reads, in order: those holding any tensor that is not vision or audio.
 * Null when the manifest keeps its tensors in another file.
 * @type {import('./artifact-range-loaders.js').listReadAheadShards} */
export function listReadAheadShards(tensors) {
  if (!tensors) return null;
  const indices = new Set();
  for (const tensor of Object.values(tensors)) {
    if (tensor.role === 'vision' || tensor.role === 'audio') continue;
    for (const { shardIndex } of tensor.spans ?? [{ shardIndex: tensor.shard }]) indices.add(shardIndex);
  }
  return [...indices].sort((a, b) => a - b);
}

/** Whole verified shards kept in memory up to maxBytes, so the ranges a loader asks for
 * come from the bytes that were checked instead of from a second download.
 * @type {import('./artifact-range-loaders.js').createRetainedSources} */
export function createRetainedSources({ shardSources, readVerifiedSource, verifiedSourceTasks, maxBytes, readAhead = null }) {
  /** @typedef {{ path: string, size: number, unreadBytes: number, task: Promise<ArrayBuffer> }} Entry */
  /** @type {Map<string, Entry>} */
  const retained = new Map();
  let totalBytes = 0;
  let released = false;

  /** @param {Entry} entry */
  function drop(entry) {
    if (retained.get(entry.path) !== entry) return;
    retained.delete(entry.path);
    totalBytes -= entry.size;
  }

  /** @param {number} index */
  function retain(index) {
    const descriptor = shardSources[index];
    if (!descriptor || descriptor.size <= 0 || descriptor.size > maxBytes / 2) return null;
    const existing = retained.get(descriptor.path);
    if (existing) return existing;
    // Verified earlier and already released: a later range reads only what it needs.
    if (verifiedSourceTasks.has(descriptor.path)) return null;
    for (const entry of retained.values()) {
      if (totalBytes + descriptor.size <= maxBytes) break;
      drop(entry);
    }
    const task = readVerifiedSource(descriptor);
    const entry = { path: descriptor.path, size: descriptor.size, unreadBytes: descriptor.size, task };
    retained.set(entry.path, entry);
    totalBytes += entry.size;
    const verified = task.then(() => {});
    verifiedSourceTasks.set(entry.path, verified);
    verified.catch(() => {
      drop(entry);
      if (verifiedSourceTasks.get(entry.path) === verified) verifiedSourceTasks.delete(entry.path);
    });
    return entry;
  }

  return {
    // Starts reading and checking the first shard before anything asks for it.
    startReadAhead() {
      if (maxBytes > 0 && !released) retain(readAhead ? readAhead[0] : 0);
    },
    // Caller-owned bytes, or null when the shard is not retained.
    async readRetainedRange(index, start, length) {
      const entry = maxBytes > 0 && !released ? retain(index) : null;
      if (!entry) return null;
      // Fetch the next shard while this one is being used.
      retain(readAhead ? readAhead.find(next => next > index) ?? -1 : index + 1);
      const source = await entry.task;
      entry.unreadBytes -= length;
      if (entry.unreadBytes <= 0) drop(entry);
      return source.slice(start, start + length);
    },
    // Final: a load that ended or failed must not start keeping shards again.
    releaseRetainedSources() {
      released = true;
      for (const entry of [...retained.values()]) drop(entry);
    },
  };
}

/** Reads the last byte of every shard. Batches keep a remote host from costing a round trip each.
 * @type {import('./artifact-range-loaders.js').listUnreadableShards} */
export async function listUnreadableShards(shardSources, readRange) {
  /** @param {{ path: string, size: number }} descriptor */
  const check = async ({ path, size }) => {
    try {
      const tail = await readRange(path, Math.max(0, size - 1), size > 0 ? 1 : 0);
      return size > 0 && tail.byteLength < 1 ? `${path}: expected at least ${size} bytes` : null;
    } catch (error) {
      return `${path}: ${error instanceof Error ? error.message : String(error)}`;
    }
  };
  /** @type {string[]} */
  const failures = [];
  for (let start = 0; start < shardSources.length; start += PREFLIGHT_CONCURRENCY) {
    const batch = await Promise.all(shardSources.slice(start, start + PREFLIGHT_CONCURRENCY).map(check));
    for (const failure of batch) if (failure !== null) failures.push(failure);
  }
  return failures;
}

/** Exact range contracts for path-backed RDRR shards.
 * @type {import('./artifact-range-loaders.js').createArtifactRangeLoaders} */
export function createArtifactRangeLoaders({ shardSources, readRange, readInto, ensureVerifiedSource, readRetainedRange }) {
  /** @type {NonNullable<import('./artifact-storage-context.js').ArtifactStorageContext['loadShardRange']>} */
  const loadShardRange = async (index, offset = 0, length = null) => {
    const descriptor = shardSources[index];
    if (!descriptor) {
      throw new Error(`Artifact shard index out of bounds: ${index}`);
    }
    const start = normalizePositiveInteger(offset, `artifact shard offset (${index})`);
    const maxLength = Math.max(0, descriptor.size - start);
    const requested = length == null
      ? maxLength
      : Math.min(maxLength, normalizePositiveInteger(length, `artifact shard length (${index})`));
    if (requested <= 0) {
      return new ArrayBuffer(0);
    }
    const retained = await readRetainedRange(index, start, requested);
    if (retained) return retained;
    await ensureVerifiedSource(descriptor.path);
    const payload = await readRange(descriptor.path, start, requested);
    return toArrayBuffer(payload, `readRange(${descriptor.path})`);
  };

  /** @type {import('./artifact-storage-context.js').ArtifactStorageContext['loadShardRangeInto']} */
  const loadShardRangeInto = readInto ? async (index, offset, destination) => {
    const descriptor = shardSources[index];
    if (!descriptor) throw new Error(`Artifact shard index out of bounds: ${index}`);
    const start = normalizePositiveInteger(offset, `artifact shard offset (${index})`);
    if (!(destination instanceof Uint8Array) || !Number.isSafeInteger(start + destination.byteLength)
      || start + destination.byteLength > descriptor.size) {
      throw new Error('Artifact readInto destination exceeds the declared shard range.');
    }
    const retained = await readRetainedRange(index, start, destination.byteLength);
    if (retained) {
      if (retained.byteLength !== destination.byteLength) {
        throw new Error(`Artifact readInto short read: ${retained.byteLength} of ${destination.byteLength}.`);
      }
      destination.set(new Uint8Array(retained));
      return destination.byteLength;
    }
    await ensureVerifiedSource(descriptor.path);
    const count = await readInto(descriptor.path, start, destination);
    if (count !== destination.byteLength) throw new Error(`Artifact readInto short read: ${count} of ${destination.byteLength}.`);
    return count;
  } : null;

  return { loadShardRange, loadShardRangeInto };
}
