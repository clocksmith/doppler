import { isDeviceLost, observeDeviceLoss } from '../memory/device-residency.js';

// Pooled buffers can stay live across arbitrarily many requests. Bound both
// named slots and structural variants together, independent of garbage collection.
// Groups stay across requests and pipeline.reset(), so the next request reuses
// them; they go when the session unloads.
const MAX_BIND_GROUPS = 2048;

/** @typedef {import('./prepared-decode-workspace.js').CachedBindGroup} CachedBindGroup */
/** What each kept group binds, for a reader that did not see it created.
 * @type {WeakMap<GPUBindGroup, CachedBindGroup>} */
const cachedGroups = new WeakMap();
/** @param {GPUBindGroup} bindGroup */
export const describeCachedBindGroup = (bindGroup) => cachedGroups.get(bindGroup);

/** A copy that stays true when the caller reuses its descriptor; null when an entry is not a buffer range.
 * @param {GPUBindGroupEntry[]} entries @returns {CachedBindGroup['entries'] | null} */
const copyEntries = (entries) => (entries.every(({ resource }) => resource && 'buffer' in resource && resource.buffer)
  ? entries.map(({ binding, resource }) => ({ binding, resource: { .../** @type {GPUBufferBinding} */ (resource) } })) : null);

/** @param {CachedBindGroup['entries']} bound @param {GPUBindGroupEntry[]} entries */
function bindsSame(bound, entries) {
  for (let i = 0; i < bound.length; i++) {
    const { binding, resource } = bound[i], next = /** @type {GPUBufferBinding} */ (entries[i]?.resource);
    if (binding !== entries[i]?.binding || resource.buffer !== next?.buffer || resource.offset !== next.offset || resource.size !== next.size) return false;
  }
  return bound.length === entries.length;
}

// Session-owned decode storage. Queue order serializes writers and all consumers
// before the next token reuses a slot. The session, never a recorder, owns it.
export class PreparedDecodeWorkspace {
  /** @type {GPUDevice} */
  #device;
  /** @type {Map<string, GPUBuffer>} */
  #buffers = new Map();
  /** @type {Set<GPUBuffer>} */
  #owned = new Set();
  /** @type {WeakMap<GPUBuffer, string>} */
  #slots = new WeakMap();
  /** @type {Map<string | number, CachedBindGroup>} */
  #bindings = new Map();
  /** @type {WeakMap<GPUBindGroupLayout | GPUBuffer, number>} */
  #ids = new WeakMap();
  #nextId = 1;
  #hits = 0;
  #misses = 0;
  #released = false;

  /** @param {GPUDevice} device */
  constructor(device) { this.#device = device; observeDeviceLoss(device); }

  #assertLive() {
    if (this.#released || isDeviceLost(this.#device)) throw new Error('Prepared decode workspace was released or its GPUDevice was lost.');
  }

  /** @param {GPUBindGroupLayout | GPUBuffer} object */
  #id(object) {
    let id = this.#ids.get(object);
    if (id === undefined) {
      id = this.#nextId++;
      this.#ids.set(object, id);
    }
    return id;
  }

  /** @param {string} slot @param {number} bytes */
  getBuffer(slot, bytes) {
    this.#assertLive();
    if (!Number.isSafeInteger(bytes) || bytes <= 0 || bytes % 4 !== 0) {
      throw new Error('Prepared decode workspace requires a positive four-byte-aligned size.');
    }
    const existing = this.#buffers.get(slot);
    if (existing) {
      if (existing.size !== bytes) throw new Error(`Prepared decode slot ${slot} changed size; create a new session.`);
      return existing;
    }
    const buffer = this.#device.createBuffer({ label: `prepared_decode_${slot}`, size: bytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.#buffers.set(slot, buffer);
    this.#owned.add(buffer);
    this.#slots.set(buffer, slot);
    return buffer;
  }

  /** @param {GPUBuffer} buffer */
  getBufferSlot(buffer) {
    this.#assertLive();
    return this.#slots.get(buffer) ?? null;
  }

  /** @param {GPUBindGroupDescriptor} descriptor */
  getCachedBindGroup(descriptor) {
    return this.#lookup(null, descriptor);
  }

  /** @param {GPUBindGroupLayout} layout @param {GPUBindGroupEntry[]} entries */
  #structuralKey(layout, entries) {
    if (!entries.length) return null;
    // A numeric key cannot alias a named slot. It only selects a candidate:
    // the exact layout and every binding are checked even on a hash collision.
    let key = this.#id(layout);
    for (const { resource } of entries) {
      if (!resource || !('buffer' in resource) || !resource.buffer) {
        return null;
      }
      key = Math.imul(key, 31) + this.#id(resource.buffer);
      key = Math.imul(key, 31) + (resource.offset ?? 0);
      key = Math.imul(key, 31) + (resource.size ?? 0);
    }
    return key;
  }

  /** @param {string} operation @param {GPUBuffer[]} outputs @param {GPUBindGroupDescriptor} descriptor */
  getBindGroupForOutputs(operation, outputs, descriptor) {
    this.#assertLive();
    const len = outputs.length;
    if (len === 1) {
      const slot = this.#slots.get(outputs[0]);
      return slot !== undefined ? this.getBindGroup(`${operation}\0${slot}`, descriptor) : this.getCachedBindGroup(descriptor);
    }
    let slotKey = '';
    for (let i = 0; i < len; i++) {
      const slot = this.#slots.get(outputs[i]);
      if (slot !== undefined) slotKey += `\0${slot}`;
    }
    return slotKey.length > 0 ? this.getBindGroup(`${operation}${slotKey}`, descriptor)
      : this.getCachedBindGroup(descriptor);
  }

  /** @param {GPUBuffer} buffer */
  ownsBuffer(buffer) { return this.#owned.has(buffer); }

  /** @param {string} slot @param {GPUBindGroupDescriptor} descriptor */
  getBindGroup(slot, descriptor) {
    return this.#lookup(slot, descriptor);
  }

  /** @param {string | null} slot @param {GPUBindGroupDescriptor} descriptor */
  #lookup(slot, descriptor) {
    this.#assertLive();
    const entries = Array.isArray(descriptor.entries) ? descriptor.entries : Array.from(descriptor.entries);
    // A one-shot iterable must also reach createBindGroup intact.
    if (entries !== descriptor.entries) descriptor = { ...descriptor, entries };
    const key = slot ?? this.#structuralKey(descriptor.layout, entries);
    if (key === null) return this.#device.createBindGroup(descriptor);
    const old = this.#bindings.get(key);
    if (old && old.layout === descriptor.layout && bindsSame(old.entries, entries)) {
      this.#hits++;
      return old.bindGroup;
    }
    const bindGroup = this.#device.createBindGroup(descriptor);
    this.#misses++;
    const bound = copyEntries(entries);
    if (bound) {
      const kept = { bindGroup, layout: descriptor.layout, label: descriptor.label ?? null, entries: bound };
      cachedGroups.set(bindGroup, kept);
      // FIFO keeps hits read-only. Eviction drops only the workspace reference;
      // recorded commands can still use the group and its descriptor.
      if (!old && this.#bindings.size >= MAX_BIND_GROUPS) {
        const oldest = this.#bindings.keys().next();
        if (!oldest.done) this.#bindings.delete(oldest.value);
      }
      this.#bindings.set(key, kept);
    } else {
      this.#bindings.delete(key);
    }
    return bindGroup;
  }

  getStats() {
    return { buffers: this.#buffers.size, bytes: [...this.#owned].reduce((sum, buffer) => sum + buffer.size, 0),
      bindings: this.#bindings.size, hits: this.#hits, misses: this.#misses };
  }

  release() {
    if (this.#released) return;
    this.#released = true;
    this.#bindings.clear();
    this.#ids = new WeakMap();
    for (const buffer of this.#owned) buffer.destroy();
    this.#buffers.clear();
    this.#owned.clear();
    this.#slots = new WeakMap();
  }
}
