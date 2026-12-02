// Content-keyed reuse of buffer-only bind groups.
//
// A GPUBindGroup is an immutable set of references. Two descriptors that name the same layout
// and the same buffers at the same offsets and sizes are interchangeable, so a decode step that
// issues thousands of dispatches over recurring buffers can reuse earlier bind groups instead of
// creating them again. Buffers are identified by object, never by label or size: a destroyed
// buffer's entry can no longer be looked up and is dropped at the next reset.

/** @type {WeakMap<object, number>} */
const objectIds = new WeakMap();
let nextObjectId = 1;

/** @param {object} value */
function identityOf(value) {
  let id = objectIds.get(value);
  if (id === undefined) {
    id = nextObjectId;
    nextObjectId += 1;
    objectIds.set(value, id);
  }
  return id;
}

/** @param {GPUBindGroupDescriptor} descriptor @returns {string | null} */
function buildBindGroupKey(descriptor) {
  const layout = descriptor?.layout;
  const entries = descriptor?.entries;
  if (!layout || typeof layout !== 'object' || !Array.isArray(entries)) {
    return null;
  }
  let key = String(identityOf(layout));
  for (const entry of entries) {
    const resource = entry?.resource;
    if (!resource || typeof resource !== 'object' || !('buffer' in resource) || !resource.buffer) {
      return null;
    }
    key += `|${entry.binding}:${identityOf(resource.buffer)}:${resource.offset ?? 0}:${resource.size ?? -1}`;
  }
  return key;
}

export const DEFAULT_BIND_GROUP_CACHE_ENTRIES = 16384;

export class BindGroupCache {
  /** @type {Map<string, GPUBindGroup>} */
  #entries = new Map();
  /** @type {number} */
  #maxEntries;
  #hits = 0;
  #misses = 0;
  #bypassed = 0;
  #resets = 0;

  /** @param {{ maxEntries?: number }} [options] */
  constructor(options = {}) {
    const maxEntries = options.maxEntries ?? DEFAULT_BIND_GROUP_CACHE_ENTRIES;
    if (!Number.isSafeInteger(maxEntries) || maxEntries <= 0) {
      throw new Error('BindGroupCache requires a positive integer maxEntries.');
    }
    this.#maxEntries = maxEntries;
  }

  /** @type {import('./bind-group-cache.js').BindGroupCache['resolve']} */
  resolve(descriptor, create) {
    const key = buildBindGroupKey(descriptor);
    if (key === null) {
      this.#bypassed += 1;
      return create(descriptor);
    }
    const cached = this.#entries.get(key);
    if (cached) {
      this.#hits += 1;
      return cached;
    }
    const bindGroup = create(descriptor);
    if (this.#entries.size >= this.#maxEntries) {
      this.#entries.clear();
      this.#resets += 1;
    }
    this.#entries.set(key, bindGroup);
    this.#misses += 1;
    return bindGroup;
  }

  getStats() {
    return {
      entries: this.#entries.size,
      hits: this.#hits,
      misses: this.#misses,
      bypassed: this.#bypassed,
      resets: this.#resets,
    };
  }

  clear() {
    this.#entries.clear();
  }
}
