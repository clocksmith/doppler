/**
 * Ordered reuse of pooled buffers for a caller that repeats one acquisition sequence. Owned by
 * a BufferPool, which exposes it as beginOrderedReuse, endOrderedReuse and releaseOrderedReuse.
 */
export declare class OrderedReuse {
  /** @param poolOrDestroy returns a buffer to the pool's buckets, or retires it when they are full */
  constructor(poolOrDestroy: (buffer: GPUBuffer) => unknown);
  getReserveStats(): { bytes: number; peakBytes: number };
  /** Starts a step over `reserve` (emptied). False when `allowed` is false or a step is active. */
  begin(reserve: GPUBuffer[], allowed: boolean): boolean;
  /** Ends the step; returns the buffers acquired and released during it, in acquisition order. */
  end(): GPUBuffer[];
  /** Returns a reserve from `end` to the buckets. Arrays not handed out by `end` are ignored. */
  release(reserve: GPUBuffer[]): void;
  /** The previous step's buffer at the current position when size and usage match, else null. */
  take(size: number, usage: GPUBufferUsageFlags): GPUBuffer | null;
  noteAcquired(buffer: GPUBuffer): void;
  /** True when the buffer belongs to the active step and is now held instead of pooled. */
  holdReleased(buffer: GPUBuffer): boolean;
  /** Empties every idle reserve in place and pools what an unfinished step holds. */
  reclaim(): boolean;
}
