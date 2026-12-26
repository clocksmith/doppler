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

/** @type {typeof import('./inkling2-expert-pool.js').createLayerClock} */
export function createLayerClock(layerOrder) {
  /** @type {Map<number, number>} */
  const visits = new Map();
  let at = -1;
  /** @param {number} layer */
  const stepsUntil = layer => {
    for (let ahead = 1; ahead <= layerOrder.length; ahead += 1) if (layerOrder[(at + ahead) % layerOrder.length] === layer) return ahead;
    return fail(`layer ${layer} is not in the execution order.`);
  };
  return {
    stepsUntil,
    enter(layer) {
      at = (at + stepsUntil(layer)) % layerOrder.length;
      visits.set(layer, (visits.get(layer) ?? 0) + 1);
    },
    visit: layer => visits.get(layer) ?? 0,
  };
}

class ExpertGroup {
  /** Least recently used first. @type {Map<string, import('./inkling2-expert-pool.js').ResidentExpert>} */
  #slots = new Map();
  /** @type {number[]} */
  #free;

  /** @param {import('./inkling2-expert-pool.js').ExpertGroupPlan} plan @param {(size: number, label: string) => GPUBuffer} allocate
   * @param {import('./inkling2-expert-pool.js').LayerClock} clock */
  constructor(plan, allocate, clock) {
    this.plan = plan;
    this.clock = clock;
    this.planes = plan.planeBytes.map((size, index) => allocate(size * plan.slots, `inkling2_pool_${plan.id}${PLANE_SUFFIXES[index]}`));
    this.amax = plan.id === 'U8' ? AMAX.map(name => allocate(plan.slots * 4, `inkling2_pool_${plan.id}_${name}`)) : [];
    this.#free = Array.from({ length: plan.slots }, (_, index) => plan.slots - 1 - index);
  }

  get resident() { return this.#slots.size; }

  /** Slot of a resident expert, now the most recently used. @param {string} key */
  touch(key) {
    const held = this.#slots.get(key);
    if (held === undefined) return undefined;
    this.#slots.delete(key); this.publish(key, held.layer, held.slot);
    return held.slot;
  }

  /**
   * Slots for `count` experts, evicting only experts the current step does not need. An expert its layer skipped on
   * its latest visit goes first, least recently used first. After those go the experts of the layer that runs again
   * last: a prompt sweeps every layer in order, so the least recently used layer is the one it reaches next.
   * @param {number} count @param {Set<string>} needed
   */
  claim(count, needed) {
    const slots = this.#free.splice(Math.max(0, this.#free.length - count)).reverse();
    const short = count - slots.length;
    if (short === 0) return { slots, evicted: 0 };
    const { clock } = this;
    const candidates = [...this.#slots].filter(([key]) => !needed.has(key))
      .map(([key, held]) => ({ key, slot: held.slot, wait: held.visit < clock.visit(held.layer) ? Infinity : clock.stepsUntil(held.layer) }))
      .sort((a, b) => a.wait === b.wait ? 0 : b.wait - a.wait);
    if (candidates.length < short) return fail('no slot can be evicted for this step.');
    for (const { key, slot } of candidates.slice(0, short)) { this.#slots.delete(key); slots.push(slot); }
    return { slots, evicted: short };
  }

  /** @param {string} key @param {number} layer @param {number} slot */
  publish(key, layer, slot) { this.#slots.set(key, { slot, layer, visit: this.clock.visit(layer) }); }
  /** @param {number} slot */
  release(slot) { this.#free.push(slot); }
}

/** @type {typeof import('./inkling2-expert-pool.js').createExpertUpload} */
export function createExpertUpload(device, size) {
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC, mappedAtCreation: true, label: 'inkling2_expert_upload' });
  /** @type {Promise<unknown>} */
  let mapped = Promise.resolve();
  return {
    async send(parts) {
      await mapped;
      const view = new Uint8Array(staging.getMappedRange()), encoder = device.createCommandEncoder({ label: 'inkling2_expert_upload' });
      let at = 0;
      for (const { data, buffer, offset } of parts) {
        view.set(data, at);
        encoder.copyBufferToBuffer(staging, at, buffer, offset, data.byteLength);
        at += data.byteLength;
      }
      staging.unmap();
      device.queue.submit([encoder.finish()]);
      mapped = staging.mapAsync(GPUMapMode.WRITE);
      mapped.catch(() => {}); // The next send reports it.
    },
    close: () => staging.destroy(),
  };
}

export class Inkling2ExpertPool {
  /** @type {Inkling2ExpertPoolOptions} */
  #options;
  #uploadBytes = 0;
  /** @type {Map<string, ExpertGroup>} */
  #groups = new Map();
  /** @type {import('./inkling2-expert-pool.js').LayerClock} */
  #clock;
  /** One per reading lane, made when first needed. @type {import('./inkling2-expert-pool.js').ExpertUpload[]} */
  #uploads = [];
  /** @type {Promise<unknown>} */
  #tail = Promise.resolve();
  #stats = { steps: 0, requested: 0, hits: 0, misses: 0, evictions: 0, bytesRead: 0, waitMs: 0, readMs: 0, uploadMs: 0 };

  /** @param {Inkling2ExpertPoolOptions} options */
  constructor(options) {
    this.#options = options;
    const { device, tensorLocations, config, gpuBuffers } = options;
    this.#clock = createLayerClock(options.layerOrder);
    const plans = planInkling2ExpertPool(tensorLocations, {
      cacheBytes: config.cacheBytes,
      maxBindingBytes: Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize),
    });
    this.#uploadBytes = Math.max(...plans.map(plan => plan.expertBytes));
    for (const plan of plans) {
      this.#groups.set(plan.id, new ExpertGroup(plan, (size, label) => {
        const buffer = acquireBuffer(size, undefined, label);
        gpuBuffers.add(buffer);
        return buffer;
      }, this.#clock));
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
    this.#clock.enter(layer);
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
    const claimed = group.claim(missing.length, needed);
    missing.forEach((row, index) => { row.slot = claimed.slots[index]; });
    this.#stats.evictions += claimed.evicted;
    let next = 0;
    /** @type {unknown} */
    let failure = null;
    /** @param {unknown} _ @param {number} index */
    const lane = async (_, index) => {
      const upload = this.#uploads[index] ??= createExpertUpload(device, this.#uploadBytes);
      while (next < missing.length) {
        const { expert, slot } = missing[next]; next += 1;
        try {
          if (failure) throw failure;
          const asked = performance.now();
          const parts = await Promise.all(planes.map(async ({ location, bytes, buffer }) =>
            ({ data: await readTensorRange(readRange, location, expert * bytes, bytes), buffer, offset: slot * bytes })));
          const arrived = performance.now();
          await upload.send(parts);
          this.#stats.readMs += arrived - asked; this.#stats.uploadMs += performance.now() - arrived;
          amax.forEach((values, index) => device.queue.writeBuffer(group.amax[index], slot * 4, new Float32Array([values[expert]])));
          group.publish(`${layer}:${expert}`, layer, slot);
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

  close() { for (const upload of this.#uploads.splice(0)) upload.close(); }

  getStats() {
    return { ...this.#stats, groups: [...this.#groups.values()].map(({ plan, resident }) => ({ id: plan.id, slots: plan.slots, resident,
      total: plan.numExperts * plan.layers.length, bytes: plan.slots * plan.expertBytes })) };
  }
}
