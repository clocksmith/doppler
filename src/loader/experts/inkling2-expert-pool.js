import { acquireBuffer } from '../../memory/buffer-pool.js';

// Inkling 2 stores every expert of a layer in four packed planes. This pool keeps as many experts as
// `cacheBytes` allows in shared plane buffers and reads the others when a step routes to them. The expert
// kernels address a plane by expert index, so a step only needs its indices rewritten as slot numbers.

/** @typedef {import('../loader-types.js').TensorLocation} TensorLocation */
/** @typedef {import('./inkling2-expert-pool.js').Inkling2ExpertPoolOptions} Inkling2ExpertPoolOptions */
/** @typedef {import('./inkling2-expert-pool.js').ExpertPlane} ExpertPlane */

const EXPERTS = /^(model\.layers\.(\d+)\.mlp\.experts)\.gate_up_proj$/;
const PLANE_SUFFIXES = Object.freeze(['.gate_up_proj', '.gate_up_proj_scale', '.down_proj', '.down_proj_scale']);
const AMAX = Object.freeze(['gate_up_proj_amax', 'down_proj_amax']);

/** @param {string} message @returns {never} */
function fail(message) { throw new Error(`[Inkling2ExpertPool] ${message}`); }

/** @type {typeof import('./inkling2-expert-pool.js').readTensorRange} */
export async function readTensorRange(readRange, location, start, length) {
  if (start < 0 || length <= 0 || start + length > location.size) fail(`range ${start}+${length} is outside a ${location.size}-byte tensor.`);
  const spans = location.spans?.length ? location.spans
    : [{ shardIndex: /** @type {number} */ (location.shardIndex), offset: location.offset ?? 0, size: location.size }];
  /** @type {{ at: number, shard: number, offset: number, size: number }[]} */
  const parts = [];
  let base = 0;
  for (const span of spans) {
    const from = Math.max(start, base), to = Math.min(start + length, base + span.size);
    if (from < to) parts.push({ at: from - start, shard: span.shardIndex, offset: span.offset + from - base, size: to - from });
    base += span.size;
  }
  const chunks = await Promise.all(parts.map(async part => {
    const data = await readRange(part.shard, part.offset, part.size);
    const bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    if (bytes.byteLength !== part.size) fail(`shard ${part.shard} returned ${bytes.byteLength} of ${part.size} bytes.`);
    return bytes;
  }));
  if (chunks.length === 1) return chunks[0];
  const joined = new Uint8Array(length);
  chunks.forEach((chunk, index) => joined.set(chunk, parts[index].at));
  return joined;
}

/** @type {typeof import('./inkling2-expert-pool.js').planInkling2ExpertPool} */
export function planInkling2ExpertPool(tensorLocations, { cacheBytes, maxBindingBytes }) {
  /** @type {Map<string, import('./inkling2-expert-pool.js').ExpertGroupPlan>} */
  const groups = new Map();
  for (const [name, location] of tensorLocations) {
    const match = EXPERTS.exec(name);
    if (!match) continue;
    const id = String(location.dtype).toUpperCase(), numExperts = location.shape[0];
    const planeBytes = PLANE_SUFFIXES.map(plane => {
      const size = tensorLocations.get(`${match[1]}${plane}`)?.size;
      if (!Number.isSafeInteger(size) || /** @type {number} */ (size) % (numExperts * 4)) fail(`${match[1]}${plane} is missing or not word-aligned per expert.`);
      return /** @type {number} */ (size) / numExperts;
    });
    const group = groups.get(id) ?? { id, numExperts, layers: [], planeBytes, expertBytes: planeBytes.reduce((sum, size) => sum + size, 0), slots: 0 };
    if (group.numExperts !== numExperts || group.planeBytes.some((size, index) => size !== planeBytes[index])) fail(`${id} layers differ in expert layout.`);
    group.layers.push(Number(match[2]));
    groups.set(id, group);
  }
  if (groups.size === 0) fail('the model has no packed experts.');
  const plans = [...groups.values()];
  const total = plans.reduce((sum, group) => sum + group.expertBytes * group.numExperts * group.layers.length, 0);
  for (const group of plans) {
    const count = group.numExperts * group.layers.length;
    const share = Math.floor(cacheBytes * (group.expertBytes * count / total) / group.expertBytes);
    group.slots = Math.min(count, share, Math.floor(maxBindingBytes / Math.max(...group.planeBytes)));
    // One step can route to every expert of a layer, and all of them must be resident together.
    if (group.slots < group.numExperts) {
      fail(`cacheBytes=${cacheBytes} holds ${group.slots} ${group.id} experts; one layer needs ${group.numExperts}.`);
    }
  }
  return plans;
}

class ExpertGroup {
  /** @type {Map<string, number>} */
  #slots = new Map();
  /** @type {number[]} */
  #free;

  /** @param {import('./inkling2-expert-pool.js').ExpertGroupPlan} plan @param {(size: number, label: string) => GPUBuffer} allocate */
  constructor(plan, allocate) {
    this.plan = plan;
    this.planes = plan.planeBytes.map((size, index) => allocate(size * plan.slots, `inkling2_pool_${plan.id}${PLANE_SUFFIXES[index]}`));
    this.amax = plan.id === 'U8' ? AMAX.map(name => allocate(plan.slots * 4, `inkling2_pool_${plan.id}_${name}`)) : [];
    this.#free = Array.from({ length: plan.slots }, (_, index) => plan.slots - 1 - index);
  }

  get resident() { return this.#slots.size; }

  /** Slot of a resident expert, now the most recently used. @param {string} key */
  touch(key) {
    const slot = this.#slots.get(key);
    if (slot === undefined) return undefined;
    this.#slots.delete(key); this.#slots.set(key, slot);
    return slot;
  }

  /** An empty slot, evicting the least recently used expert the current step does not need. @param {Set<string>} needed */
  claim(needed) {
    const free = this.#free.pop();
    if (free !== undefined) return { slot: free, evicted: false };
    for (const [key, slot] of this.#slots) {
      if (needed.has(key)) continue;
      this.#slots.delete(key);
      return { slot, evicted: true };
    }
    return fail('no slot can be evicted for this step.');
  }

  /** @param {string} key @param {number} slot */
  publish(key, slot) { this.#slots.set(key, slot); }
  /** @param {number} slot */
  release(slot) { this.#free.push(slot); }
}

export class Inkling2ExpertPool {
  /** @type {Inkling2ExpertPoolOptions} */
  #options;
  /** @type {Map<string, ExpertGroup>} */
  #groups = new Map();
  /** @type {Promise<unknown>} */
  #tail = Promise.resolve();
  #stats = { steps: 0, requested: 0, hits: 0, misses: 0, evictions: 0, bytesRead: 0, waitMs: 0, readMs: 0, uploadMs: 0 };

  /** @param {Inkling2ExpertPoolOptions} options */
  constructor(options) {
    this.#options = options;
    const { device, tensorLocations, config, gpuBuffers } = options;
    const plans = planInkling2ExpertPool(tensorLocations, {
      cacheBytes: config.cacheBytes,
      maxBindingBytes: Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize),
    });
    for (const plan of plans) {
      this.#groups.set(plan.id, new ExpertGroup(plan, (size, label) => {
        const buffer = acquireBuffer(size, undefined, label);
        gpuBuffers.add(buffer);
        return buffer;
      }));
    }
  }

  /** @type {import('./inkling2-expert-pool.js').Inkling2ExpertPool['openLayer']} */
  openLayer(layer, id, amax) {
    const group = this.#groups.get(id);
    if (!group?.plan.layers.includes(layer)) return fail(`layer ${layer} has no ${id} experts.`);
    const prefix = `model.layers.${layer}.mlp.experts`;
    const planes = PLANE_SUFFIXES.map((name, index) => ({
      location: /** @type {TensorLocation} */ (this.#options.tensorLocations.get(`${prefix}${name}`)),
      bytes: group.plan.planeBytes[index], buffer: group.planes[index],
    }));
    if (group.amax.length !== amax.length || amax.some(values => values.length !== group.plan.numExperts)) fail(`layer ${layer} amax does not match its experts.`);
    return {
      planes: group.planes, amax: group.amax,
      place: indices => {
        const run = this.#tail.then(() => this.#place(layer, group, planes, amax, indices));
        this.#tail = run.catch(() => {});
        return run;
      },
    };
  }

  /** @param {number} layer @param {ExpertGroup} group @param {ExpertPlane[]} planes @param {readonly Float32Array[]} amax @param {Uint32Array} indices */
  async #place(layer, group, planes, amax, indices) {
    const started = performance.now(), { device, readRange, config } = this.#options;
    const experts = [...new Set(indices)], needed = new Set(experts.map(expert => `${layer}:${expert}`));
    /** @type {Map<number, number>} */
    const slots = new Map();
    /** @type {{ expert: number, slot: number }[]} */
    const missing = [];
    for (const expert of experts) {
      if (expert >= group.plan.numExperts) fail(`layer ${layer} routed to expert ${expert} of ${group.plan.numExperts}.`);
      const slot = group.touch(`${layer}:${expert}`);
      if (slot !== undefined) slots.set(expert, slot);
      else missing.push({ expert, slot: -1 });
    }
    for (const row of missing) {
      const claimed = group.claim(needed);
      row.slot = claimed.slot;
      if (claimed.evicted) this.#stats.evictions += 1;
    }
    let next = 0;
    /** @type {unknown} */
    let failure = null;
    const lane = async () => {
      while (next < missing.length) {
        const { expert, slot } = missing[next]; next += 1;
        try {
          if (failure) throw failure;
          await Promise.all(planes.map(async ({ location, bytes, buffer }) => {
            const asked = performance.now();
            const data = await readTensorRange(readRange, location, expert * bytes, bytes);
            const arrived = performance.now();
            device.queue.writeBuffer(buffer, slot * bytes, data.buffer, data.byteOffset, data.byteLength);
            this.#stats.readMs += arrived - asked; this.#stats.uploadMs += performance.now() - arrived;
          }));
          amax.forEach((values, index) => device.queue.writeBuffer(group.amax[index], slot * 4, new Float32Array([values[expert]])));
          group.publish(`${layer}:${expert}`, slot);
          slots.set(expert, slot);
        } catch (cause) { failure ??= cause; group.release(slot); }
      }
    };
    await Promise.all(Array.from({ length: Math.min(config.readConcurrency, missing.length) }, lane));
    if (failure) throw failure;
    this.#stats.steps += 1; this.#stats.requested += experts.length; this.#stats.misses += missing.length;
    this.#stats.hits += experts.length - missing.length;
    this.#stats.bytesRead += missing.length * group.plan.expertBytes; this.#stats.waitMs += performance.now() - started;
    return indices.map(expert => /** @type {number} */ (slots.get(expert)));
  }

  getStats() {
    return { ...this.#stats, groups: [...this.#groups.values()].map(({ plan, resident }) => ({ id: plan.id, slots: plan.slots, resident,
      total: plan.numExperts * plan.layers.length, bytes: plan.slots * plan.expertBytes })) };
  }
}
