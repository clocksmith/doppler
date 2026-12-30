/**
 * Heap Manager
 * Agent-A | Domain: memory/
 *
 * Manages host-memory allocation for model weights using lazily allocated
 * segmented ArrayBuffers with virtual addressing (`strategy` is always `'SEGMENTED'`).
 *
 * @module memory/heap-manager
 */

import { MemoryStrategy } from './capability.js';

/**
 * HeapManager - Segmented host-memory allocator
 */
export declare class HeapManager {
  /**
   * Initialize heap manager using segmented allocation limits
   */
  init(): Promise<void>;

  /**
   * Allocate buffer for model data
   * @param size - Size in bytes
   */
  allocate(size: number): {
    virtualAddress: number;
    size: number;
    view: Uint8Array;
    /** Always `'SEGMENTED'` (`'MEMORY64'` is never returned). */
    strategy: MemoryStrategy;
    segmentIndex?: number;
    segmentOffset?: number;
  };

  /**
   * Read data from virtual address
   * @param virtualAddress - Virtual address to read from
   * @param length - Number of bytes to read
   */
  read(virtualAddress: number, length: number): Uint8Array;

  /**
   * Write data to virtual address
   * @param virtualAddress - Virtual address to write to
   * @param data - Data to write
   */
  write(virtualAddress: number, data: Uint8Array): void;

  /**
   * Get raw buffer for GPU upload
   * @param virtualAddress - Virtual address
   * @param length - Number of bytes
   */
  getBufferSlice(virtualAddress: number, length: number): ArrayBuffer;

  /**
   * Get memory stats
   */
  getStats(): {
    /** `null` before `init()`, always `'SEGMENTED'` after `init()` (`'MEMORY64'` is never returned). */
    strategy: MemoryStrategy | null;
    totalAllocated: number;
    segmentCount: number;
    /** Always `0` (kept for compatibility). */
    memory64HeapSize: number;
    allocated?: number;
    limit?: number;
    maxSize?: number;
  };

  /**
   * Free all memory (for model unload)
   */
  reset(): void;
}

/**
 * Get the global heap manager instance
 */
export function getHeapManager(): HeapManager;
