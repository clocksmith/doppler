export interface TimestampQueryBlock {
  querySet: GPUQuerySet; queryBuffer: GPUBuffer; readbackBuffer: GPUBuffer; capacity: number; used: number;
}

/** The timestamp queries of one recorder. The device limits one query set; the profiler's
 * maxQueries limits all sets of the recorder together. It owns every set and buffer until
 * destroy(); a set that is only partly allocated when an allocation fails is destroyed. The
 * constructor throws when the first set cannot be allocated.
 */
export class RecorderTimestamps {
  constructor(device: GPUDevice & { limits: GPUSupportedLimits & { maxQuerySetSize?: number } }, label: string);
  /** Two queries for one pass, at start and start + 1 of the block's set; null when no more fit. */
  takePair(): { block: TimestampQueryBlock; start: number } | null;
  /** Submits the copy of every used query to its readback buffer. */
  resolve(): void;
  /** Maps the readback buffers; the values are valid until destroy(). */
  read(): Promise<Map<TimestampQueryBlock, BigUint64Array>>;
  destroy(): void;
}
