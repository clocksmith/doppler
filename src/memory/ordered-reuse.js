// Ordered reuse of pooled buffers.
//
// A caller that repeats one acquisition sequence (one decode step of a fixed-loop model records
// the same operations every token) gets the same buffer at the same position each time. That
// lets bind groups recur across steps, and it avoids re-creating buffers the per-bucket pool
// limit would otherwise destroy between steps. The buffers of a finished step are a reserve:
// held out of the buckets, still charged to the pool, and reclaimable by it at any time.

/**
 * @typedef {{ previous: GPUBuffer[], cursor: number, acquired: GPUBuffer[],
 *   acquiredSet: Set<GPUBuffer>, released: Set<GPUBuffer> }} OrderedStep
 */

export class OrderedReuse {
  /** @type {(buffer: GPUBuffer) => unknown} */
  #poolOrDestroy;
  /** @type {OrderedStep | null} */
  #step = null;
  /** @type {Set<GPUBuffer[]>} */
  #idleReserves = new Set();
  #reservePeakBytes = 0;

  // Count only finished-step reserves. The allocated-byte peak covers active steps.
  #reserveBytes() {
    let bytes = 0;
    for (const reserve of this.#idleReserves) {
      for (const buffer of reserve) bytes += buffer.size;
    }
    return bytes;
  }

  getReserveStats() {
    return { bytes: this.#reserveBytes(), peakBytes: this.#reservePeakBytes };
  }

  /** @param {(buffer: GPUBuffer) => unknown} poolOrDestroy */
  constructor(poolOrDestroy) {
    this.#poolOrDestroy = poolOrDestroy;
  }

  /** @param {GPUBuffer[]} reserve @param {boolean} allowed */
  begin(reserve, allowed) {
    // Only a reserve still listed here is trusted; anything else was already reclaimed.
    const previous = this.#idleReserves.delete(reserve) ? reserve.splice(0) : [];
    if (!allowed || this.#step) {
      this.#poolAll(previous);
      return false;
    }
    this.#step = { previous, cursor: 0, acquired: [], acquiredSet: new Set(), released: new Set() };
    return true;
  }

  end() {
    const step = this.#step;
    if (!step) return [];
    this.#step = null;
    this.#poolAll(step.previous.slice(step.cursor));
    const reserve = step.acquired.filter((buffer) => step.released.has(buffer));
    if (reserve.length > 0) {
      this.#idleReserves.add(reserve);
      this.#reservePeakBytes = Math.max(this.#reservePeakBytes, this.#reserveBytes());
    }
    return reserve;
  }

  /** @param {GPUBuffer[]} reserve */
  release(reserve) {
    if (this.#idleReserves.delete(reserve)) this.#poolAll(reserve.splice(0));
  }

  // The buffer the previous step had at this position, when it still fits.
  /** @param {number} size @param {GPUBufferUsageFlags} usage @returns {GPUBuffer | null} */
  take(size, usage) {
    const step = this.#step;
    if (!step || step.cursor >= step.previous.length) return null;
    const candidate = step.previous[step.cursor];
    if (candidate.size === size && candidate.usage === usage) {
      step.cursor += 1;
      return candidate;
    }
    // The sequence changed. The rest of the previous step goes back to the buckets; this
    // step's own order becomes the next one.
    this.#poolAll(step.previous.splice(step.cursor));
    return null;
  }

  /** @param {GPUBuffer} buffer */
  noteAcquired(buffer) {
    const step = this.#step;
    if (!step) return;
    step.acquired.push(buffer);
    step.acquiredSet.add(buffer);
  }

  // True when the released buffer belongs to the active step and is now held for its reserve.
  /** @param {GPUBuffer} buffer */
  holdReleased(buffer) {
    const step = this.#step;
    if (!step || !step.acquiredSet.has(buffer) || step.released.has(buffer)) return false;
    step.released.add(buffer);
    return true;
  }

  // Move every idle reserve, and what an unfinished step holds, into the buckets.
  reclaim() {
    let reclaimed = 0;
    for (const reserve of this.#idleReserves) {
      reclaimed += reserve.length;
      this.#poolAll(reserve.splice(0));
    }
    this.#idleReserves.clear();
    const step = this.#step;
    if (step) {
      const rest = step.previous.splice(step.cursor);
      const released = step.acquired.filter((buffer) => step.released.has(buffer));
      step.acquired = step.acquired.filter((buffer) => !step.released.has(buffer));
      for (const buffer of released) step.acquiredSet.delete(buffer);
      step.released.clear();
      reclaimed += rest.length + released.length;
      this.#poolAll(rest);
      this.#poolAll(released);
    }
    return reclaimed > 0;
  }

  /** @param {GPUBuffer[]} buffers */
  #poolAll(buffers) {
    for (const buffer of buffers) this.#poolOrDestroy(buffer);
  }
}
