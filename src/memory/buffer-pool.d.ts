/**
 * GPU Buffer Pool - Efficient Buffer Allocation and Reuse
 *
 * Manages GPU buffer allocation with pooling for reuse,
 * reducing allocation overhead during inference.
 */

import type { BufferPoolConfigSchema } from '../config/schema/index.js';

/**
 * Pool statistics
 */
export interface PoolStats {
  /** Pool-owned allocations only; direct session/device allocations are separate. */
  /** Finished-step buffers reserved for ordered reuse, across sessions on this pool. */
  orderedReuse: { bytes: number; peakBytes: number };
  resources: Record<'retainedModel' | 'active' | 'reusable' | 'deferredCleanup', {
    bytes: number;
    count: number;
  }>;
  allocations: number;
  reuses: number;
  totalBytesAllocated: number;
  peakBytesAllocated: number;
  currentBytesAllocated: number;
  totalBytesRequested: number;
  peakBytesRequested: number;
  currentBytesRequested: number;
  activeBuffers: number;
  pooledBuffers: number;
  budgetMaxBytes: number;
  budgetUtilization: number;
  hitRate: string;
}

export interface LabelStats {
  label: string;
  bytes: number;
  count: number;
}

/**
 * Pool configuration
 */
export interface PoolConfig {
  maxPoolSizePerBucket: number;
  maxTotalPooledBuffers: number;
  enablePooling: boolean;
  alignmentBytes: number;
}

/**
 * Buffer usage flags for different operations
 */
export declare const BufferUsage: {
  readonly STORAGE: number;
  readonly STORAGE_READ: number;
  readonly UNIFORM: number;
  readonly STAGING_READ: number;
  readonly STAGING_WRITE: number;
};

/**
 * Tracked buffer metadata for leak detection
 */
interface BufferMetadata {
  size: number;
  usage: GPUBufferUsageFlags;
  label?: string;
  acquiredAt: number;
  stackTrace?: string;
}

/**
 * Buffer Pool for efficient GPU memory reuse
 */
export declare class BufferPool {
  constructor(debugMode?: boolean, schemaConfig?: BufferPoolConfigSchema, device?: GPUDevice | null);

  /**
   * Get or create a buffer of the specified size
   */
  acquire(size: number, usage?: GPUBufferUsageFlags, label?: string): GPUBuffer;

  /**
   * Release a buffer back to the pool
   */
  release(buffer: GPUBuffer): void;
  /**
   * Ordered reuse for a caller that repeats one acquisition sequence, such as one decode step
   * of a fixed-loop model. Until endOrderedReuse, acquisitions take the buffers of `reserve` in
   * order while size and usage match, so each position gets the buffer it had last time.
   * `reserve` must be the array the last endOrderedReuse returned; it is emptied. Returns false
   * when another ordered step is active or pooling is off, and then the reserve goes to the pool.
   */
  beginOrderedReuse(reserve?: GPUBuffer[]): boolean;
  /**
   * Ends the step and returns its reserve: the buffers acquired and released during it, in
   * acquisition order, held out of the buckets. The pool keeps the reserve reclaimable: a
   * budget trim, clearPool or destroy empties the returned array in place.
   */
  endOrderedReuse(): GPUBuffer[];
  /** Returns a reserve from endOrderedReuse to the pool once its owner is finished. */
  releaseOrderedReuse(reserve: GPUBuffer[]): void;

  /**
   * Force-dispose an active buffer instead of returning it to the pool.
   * Use for error paths where the buffer contents or device state may be invalid.
   */
  discard(buffer: GPUBuffer): void;

  /**
   * Check if a buffer is currently tracked as active by the pool
   */
  isActiveBuffer(buffer: GPUBuffer): boolean;

  /**
   * Get the requested size for a pooled buffer
   */
  getRequestedSize(buffer: GPUBuffer): number;

  /**
   * Detect leaked buffers (debug mode)
   */
  detectLeaks(thresholdMs?: number): BufferMetadata[];

  /**
   * Create a staging buffer for CPU readback
   */
  createStagingBuffer(size: number): GPUBuffer;

  /**
   * Create a staging buffer for CPU upload
   */
  createUploadBuffer(size: number): GPUBuffer;

  /**
   * Create a uniform buffer
   */
  createUniformBuffer(size: number): GPUBuffer;

  /**
   * Upload data to GPU buffer
   */
  uploadData(buffer: GPUBuffer, data: ArrayBuffer | ArrayBufferView, offset?: number): void;

  /**
   * Read data from GPU buffer
   * NOTE: GPU readbacks are expensive (0.5-2ms overhead per call). Use sparingly.
   */
  readBuffer(buffer: GPUBuffer, size?: number): Promise<ArrayBuffer>;

  /**
   * Read a byte range from GPU buffer.
   * offset must be 4-byte aligned.
   */
  readBufferSlice(buffer: GPUBuffer, offset: number, size: number,
    recorder?: Pick<import('../gpu/command-recorder.js').CommandRecorder, 'device' | 'getEncoder' | 'submitPartial'> | null): Promise<ArrayBuffer>;

  /**
   * Clear all pooled buffers
   */
  clearPool(): void;

  /** Await and retire buffers already deferred at this call's boundary.
   * Does not close the pool or release active/reusable allocations.
   * Unconfirmed completion or destruction failure rejects, retaining ownership.
   */
  settleDeferredDestruction(): Promise<void>;

  /**
   * Close the pool and retire its buffers after their completion boundary.
   * Confirmed device loss retires buffers without requesting another queue wait.
   * Unconfirmed completion/destroy failures stay owned; another call retries.
   */
  destroy(): void;

  /**
   * Get pool statistics
   */
  getStats(): PoolStats;

  /** O(1) access to the same maintained scalar as getStats().currentBytesAllocated.
   * Includes active/reusable pool allocations; preserves existing deferred-retirement
   * accounting. This is not the device-wide live-byte or system-VRAM measurement.
   */
  getCurrentBytesAllocated(): number;

  /**
   * Get aggregated stats by buffer label (active buffers only)
   */
  getLabelStats(): LabelStats[];

  /**
   * Configure pool settings
   */
  configure(config: Partial<PoolConfig>): void;

  /**
   * Force budget reclaim by trimming pooled buffers.
   */
  forceReclaim(targetRatio?: number | null): void;
}

/**
 * Get the global buffer pool for the current device epoch.
 * If the active device has changed or was lost, a fresh global pool is created.
 */
/**
 * Installs the GPU device owner's current-device resolver used by the ambient
 * convenience API (acquireBuffer, getBufferPool() without a device, ...).
 * gpu/device.js installs it when loaded; explicit-device pools never use it.
 */
export function installBufferPoolDeviceRuntime(getCurrentDevice: () => GPUDevice | null): void;

export function getBufferPool(device?: GPUDevice | null): BufferPool;

/**
 * Destroy the global buffer pool
 */
export function destroyBufferPool(device?: GPUDevice | null): void;

// Convenience exports for common operations
export declare const createStagingBuffer: (size: number) => GPUBuffer;
export declare const createUniformBuffer: (size: number) => GPUBuffer;
export declare const acquireBuffer: (size: number, usage?: GPUBufferUsageFlags, label?: string) => GPUBuffer;
export declare const releaseBuffer: (buffer: GPUBuffer) => void;
export declare const discardBuffer: (buffer: GPUBuffer) => void;
export declare const isBufferActive: (buffer: GPUBuffer) => boolean;
export declare function markPersistentBuffer(buffer: GPUBuffer): void;
export declare function isPersistentBuffer(buffer: GPUBuffer): boolean;
export declare class PersistentBufferSet extends Set<GPUBuffer> {}
export declare const getBufferRequestedSize: (buffer: GPUBuffer) => number;
export declare const uploadData: (buffer: GPUBuffer, data: ArrayBuffer | ArrayBufferView, offset?: number) => void;
export declare const readBuffer: (buffer: GPUBuffer, size?: number) => Promise<ArrayBuffer>;
/** An owning recorder appends the copy before its partial submission; mapping still waits for completion. */
export declare const readBufferSlice: (buffer: GPUBuffer, offset: number, size: number,
  recorder?: Pick<import('../gpu/command-recorder.js').CommandRecorder, 'device' | 'getEncoder' | 'submitPartial'> | null) => Promise<ArrayBuffer>;
export declare const forceBufferPoolReclaim: (targetRatio?: number | null) => void;
