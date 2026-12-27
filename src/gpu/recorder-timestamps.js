import { getRuntimeConfig } from '../config/runtime.js';
import { log } from '../debug/index.js';

let didLogQueryFallback = false;

/**
 * One query set with its buffers, or null when the recorder has used up maxQueries.
 * @param {ConstructorParameters<typeof import('./recorder-timestamps.js').RecorderTimestamps>[0]} device
 * @param {string} label
 * @param {number} allocatedQueries
 * @returns {import('./recorder-timestamps.js').TimestampQueryBlock | null}
 */
function createQueryBlock(device, label, allocatedQueries) {
  let querySet = null;
  let queryBuffer = null;
  let readbackBuffer = null;
  try {
    const runtimeProfiler = getRuntimeConfig().shared?.debug?.profiler;
    if (!runtimeProfiler) {
      throw new Error('runtime.shared.debug.profiler is required.');
    }
    const { maxQueries, defaultQueryLimit } = runtimeProfiler;
    const deviceLimit = device.limits?.maxQuerySetSize;
    const hasDeviceLimit = typeof deviceLimit === 'number' && Number.isFinite(deviceLimit) && deviceLimit > 0;
    const limit = hasDeviceLimit
      ? deviceLimit
      : defaultQueryLimit;
    const remaining = maxQueries - allocatedQueries;
    if (allocatedQueries > 0 && remaining < 2) {
      return null;
    }
    const capacity = Math.min(remaining, limit);
    if (!hasDeviceLimit && !didLogQueryFallback) {
      log.warn(
        'CommandRecorder',
        `maxQuerySetSize unavailable; using fallback ${defaultQueryLimit}`
      );
      didLogQueryFallback = true;
    }

    querySet = device.createQuerySet({
      type: 'timestamp',
      count: capacity,
    });

    // Buffer to hold query results (8 bytes per timestamp = BigUint64)
    queryBuffer = device.createBuffer({
      label: `${label}_query_buffer`,
      size: capacity * 8,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });

    // Readback buffer
    readbackBuffer = device.createBuffer({
      label: `${label}_readback_buffer`,
      size: capacity * 8,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    return { querySet, queryBuffer, readbackBuffer, capacity, used: 0 };
  } catch (error) {
    readbackBuffer?.destroy();
    queryBuffer?.destroy();
    querySet?.destroy();
    throw error;
  }
}

// A device limits how many passes one query set can time, and one decode batch can
// record more, so a recorder fills as many sets as it needs, up to maxQueries.
export class RecorderTimestamps {
  #device;
  #label;
  /** @type {import('./recorder-timestamps.js').TimestampQueryBlock[]} */
  #blocks = [];
  /** @type {GPUBuffer[]} */
  #mapped = [];
  #exhausted = false;

  /**
   * @param {ConstructorParameters<typeof import('./recorder-timestamps.js').RecorderTimestamps>[0]} device
   * @param {string} label
   */
  constructor(device, label) {
    this.#device = device;
    this.#label = label;
    const first = createQueryBlock(device, label, 0);
    if (first) this.#blocks.push(first);
  }

  #addBlock() {
    const allocated = this.#blocks.reduce((sum, block) => sum + block.capacity, 0);
    let block = null;
    try {
      block = createQueryBlock(this.#device, this.#label, allocated);
    } catch (error) {
      log.warn('CommandRecorder', `Failed to add timestamp queries: ${error}`);
    }
    if (block) this.#blocks.push(block);
    else this.#exhausted = true;
    return block;
  }

  takePair() {
    if (this.#exhausted) return null;
    /** @type {import('./recorder-timestamps.js').TimestampQueryBlock | null} */
    let block = this.#blocks[this.#blocks.length - 1];
    if (block.used + 2 > block.capacity) block = this.#addBlock();
    if (!block) return null;
    const start = block.used;
    block.used += 2;
    return { block, start };
  }

  resolve() {
    const encoder = this.#device.createCommandEncoder({ label: 'profile_resolve' });
    for (const { querySet, queryBuffer, readbackBuffer, used } of this.#blocks) {
      if (used === 0) continue;
      encoder.resolveQuerySet(querySet, 0, used, queryBuffer, 0);
      encoder.copyBufferToBuffer(queryBuffer, 0, readbackBuffer, 0, used * 8);
    }
    this.#device.queue.submit([encoder.finish()]);
  }

  async read() {
    const timestamps = new Map();
    for (const block of this.#blocks) {
      if (block.used === 0) continue;
      await block.readbackBuffer.mapAsync(GPUMapMode.READ);
      this.#mapped.push(block.readbackBuffer);
      timestamps.set(block, new BigUint64Array(block.readbackBuffer.getMappedRange()));
    }
    return timestamps;
  }

  destroy() {
    for (const buffer of this.#mapped) buffer.unmap();
    for (const { querySet, queryBuffer, readbackBuffer } of this.#blocks) {
      querySet.destroy();
      queryBuffer.destroy();
      readbackBuffer.destroy();
    }
    this.#mapped = [];
    this.#blocks = [];
    this.#exhausted = true;
  }
}
