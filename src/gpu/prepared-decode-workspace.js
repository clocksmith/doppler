import { isDeviceLost, observeDeviceLoss } from '../memory/device-residency.js';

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
  /** @type {Map<string, { layout: GPUBindGroupLayout; bindGroup: GPUBindGroup; entries: Array<{ binding: number; buffer: GPUBuffer; offset?: number; size?: number }> }>} */
  #bindings = new Map();
  /** @type {WeakMap<GPUBindGroupLayout, WeakMap<GPUBuffer, any>>} */
  #structuralCache = new WeakMap();
  #hits = 0;
  #misses = 0;
  #released = false;

  /** @param {GPUDevice} device */
  constructor(device) { this.#device = device; observeDeviceLoss(device); }

  /** @param {string} slot @param {number} bytes */
  getBuffer(slot, bytes) {
    if (this.#released || isDeviceLost(this.#device)) throw new Error('Prepared decode workspace was released or its GPUDevice was lost.');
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
    if (this.#released || isDeviceLost(this.#device)) throw new Error('Prepared decode workspace was released or its GPUDevice was lost.');
    return this.#slots.get(buffer) ?? null;
  }

  /** @param {GPUBindGroupDescriptor} descriptor */
  getCachedBindGroup(descriptor) {
    if (this.#released || isDeviceLost(this.#device)) throw new Error('Prepared decode workspace was released or its GPUDevice was lost.');
    const entries = Array.isArray(descriptor.entries) ? descriptor.entries : Array.from(descriptor.entries);
    const len = entries.length;
    if (len === 0) return this.#device.createBindGroup(descriptor);
    // A trie: one WeakMap level per bound buffer, then a list of { offsets, sizes } variants.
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
      const item = node[k];
      if (item.len === len) {
        let match = true;
        for (let i = 0; i < len; i++) {
          const r = entries[i].resource;
          if (item.bindings[i] !== entries[i].binding || item.offsets[i] !== r.offset || item.sizes[i] !== r.size) {
            match = false;
            break;
          }
        }
        if (match) {
          this.#hits++;
          return item.bindGroup;
        }
      }
    }
    const bindGroup = this.#device.createBindGroup(descriptor);
    this.#misses++;
    node.push({
      len,
      bindings: entries.map(e => e.binding),
      offsets: entries.map(e => e.resource.offset),
      sizes: entries.map(e => e.resource.size),
      bindGroup,
    });
    return bindGroup;
  }

  /** @param {string} operation @param {GPUBuffer[]} outputs @param {GPUBindGroupDescriptor} descriptor */
  getBindGroupForOutputs(operation, outputs, descriptor) {
    if (this.#released || isDeviceLost(this.#device)) throw new Error('Prepared decode workspace was released or its GPUDevice was lost.');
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
    if (this.#released || isDeviceLost(this.#device)) throw new Error('Prepared decode workspace was released or its GPUDevice was lost.');
    const entries = Array.isArray(descriptor.entries) ? descriptor.entries : Array.from(descriptor.entries);
    const old = this.#bindings.get(slot);
    if (old && old.layout === descriptor.layout && old.entries.length === entries.length) {
      let match = true;
      for (let i = 0; i < entries.length; i++) {
        const entry = entries[i];
        const previous = old.entries[i];
        const resource = entry.resource;
        if (!resource || !('buffer' in resource) || previous.binding !== entry.binding
          || previous.buffer !== resource.buffer || previous.offset !== resource.offset
          || previous.size !== resource.size) {
          match = false;
          break;
        }
      }
      if (match) {
        this.#hits++;
        return old.bindGroup;
      }
    }
    const bindGroup = this.#device.createBindGroup(descriptor);
    this.#misses++;
    const snapshots = [];
    for (const entry of entries) {
      if (!entry.resource || !('buffer' in entry.resource)) {
        this.#bindings.delete(slot);
        return bindGroup;
      }
      snapshots.push({ binding: entry.binding, buffer: entry.resource.buffer,
        offset: entry.resource.offset, size: entry.resource.size });
    }
    this.#bindings.set(slot, { layout: descriptor.layout, bindGroup, entries: snapshots });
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
