import { isDeviceLost, observeDeviceLoss } from '../memory/device-residency.js';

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
  /** @type {Map<string, CachedBindGroup>} */
  #bindings = new Map();
  /** @type {WeakMap<GPUBindGroupLayout, WeakMap<GPUBuffer, any>>} */
  #structuralCache = new WeakMap();
  #hits = 0;
  #misses = 0;
  #released = false;

  /** @param {GPUDevice} device */
  constructor(device) { this.#device = device; observeDeviceLoss(device); }

  #assertLive() {
    if (this.#released || isDeviceLost(this.#device)) throw new Error('Prepared decode workspace was released or its GPUDevice was lost.');
  }

  /** @param {GPUBindGroupDescriptor} descriptor @param {GPUBindGroupEntry[]} from */
  #create(descriptor, from) {
    const bindGroup = this.#device.createBindGroup(descriptor), entries = copyEntries(from);
    this.#misses++;
    const kept = entries && { bindGroup, layout: descriptor.layout, label: descriptor.label ?? null, entries };
    if (kept) cachedGroups.set(bindGroup, kept);
    return { bindGroup, kept };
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
    this.#assertLive();
    const entries = Array.isArray(descriptor.entries) ? descriptor.entries : Array.from(descriptor.entries);
    const len = entries.length;
    if (len === 0) return this.#device.createBindGroup(descriptor);
    // A trie: one WeakMap level per bound buffer, then a list of offset and size variants.
    /** @type {any} */
    let node = this.#structuralCache.get(descriptor.layout);
    if (!node) {
      node = new WeakMap();
      this.#structuralCache.set(descriptor.layout, node);
    }
    for (let i = 0; i < len; i++) {
      const resource = entries[i].resource;
      if (!resource || !('buffer' in resource) || !resource.buffer) {
        return this.#device.createBindGroup(descriptor);
      }
      const buf = resource.buffer;
      let next = node.get(buf);
      if (!next) {
        next = i === len - 1 ? [] : new WeakMap();
        node.set(buf, next);
      }
      node = next;
    }
    for (let k = 0; k < node.length; k++) {
      if (bindsSame(node[k].entries, entries)) {
        this.#hits++;
        return node[k].bindGroup;
      }
    }
    const { bindGroup, kept } = this.#create(descriptor, entries);
    node.push(kept);
    return bindGroup;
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
    this.#assertLive();
    const entries = Array.isArray(descriptor.entries) ? descriptor.entries : Array.from(descriptor.entries);
    const old = this.#bindings.get(slot);
    if (old && old.layout === descriptor.layout && bindsSame(old.entries, entries)) {
      this.#hits++;
      return old.bindGroup;
    }
    const { bindGroup, kept } = this.#create(descriptor, entries);
    if (kept) this.#bindings.set(slot, kept);
    else this.#bindings.delete(slot);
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
    this.#structuralCache = new WeakMap();
    for (const buffer of this.#owned) buffer.destroy();
    this.#buffers.clear();
    this.#owned.clear();
    this.#slots = new WeakMap();
  }
}
