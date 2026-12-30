

import { getMemoryCapabilities } from './capability.js';
import { AddressTable } from './address-table.js';
import { getRuntimeConfig } from '../config/runtime.js';
import { log } from '../debug/index.js';
import { GB, MB } from '../config/schema/index.js';

// ============================================================================
// Heap Manager Class
// ============================================================================


export class HeapManager {
  
  #strategy = null;
  
  #segments = [];
  
  #addressTable = null;
  
  #initialized = false;
  
  #totalAllocated = 0;

  
  async init() {
    if (this.#initialized) return;

    const caps = await getMemoryCapabilities();
    this.#strategy = caps.strategy;

    await this.#initSegmented(caps.segmentedLimits);

    this.#initialized = true;
    log.info('HeapManager', `Initialized with strategy: ${this.#strategy}`);
  }

  
  async #initSegmented(limits) {
    this.#addressTable = new AddressTable(limits.maxSegmentSize);
    this.#segments = [];

    log.info(
      'HeapManager',
      `Segmented heap: ${limits.maxSegmentSize / GB}GB per segment (lazy allocation)`
    );
  }

  
  #allocateSegment() {
    const segmentSize =  (this.#addressTable).segmentSize;

    try {
      
      const segment = {
        index: this.#segments.length,
        buffer: new ArrayBuffer(segmentSize),
        used: 0,
      };
      this.#segments.push(segment);
      log.info(
        'HeapManager',
        `Allocated segment ${segment.index}: ${(segmentSize / MB).toFixed(0)}MB`
      );
      return segment;
    } catch (e) {
      // If allocation fails, try smaller sizes
      const { segmentFallbackSizes } = getRuntimeConfig().shared.memory.segmentAllocation;

      for (const size of segmentFallbackSizes) {
        if (size >= segmentSize) continue; // Already tried this size
        try {
          
          const segment = {
            index: this.#segments.length,
            buffer: new ArrayBuffer(size),
            used: 0,
          };
          this.#segments.push(segment);
          // Update address table's segment size for consistency
           (this.#addressTable).segmentSize = size;
          log.warn('HeapManager', `Allocation fallback to ${size / MB}MB segment`);
          return segment;
        } catch {
          continue;
        }
      }

      throw new Error(
        `Failed to allocate segment: ${ (e).message}. Try closing other tabs.`
      );
    }
  }

  
  allocate(size) {
    if (!this.#initialized) {
      throw new Error('HeapManager not initialized. Call init() first.');
    }

    return this.#allocateSegmented(size);
  }

  
  #allocateSegmented(size) {
    if (size === 0 && this.#segments.length === 0) {
      return {
        virtualAddress: 0,
        size: 0,
        view: new Uint8Array(0),
        segmentIndex: 0,
        segmentOffset: 0,
        strategy: 'SEGMENTED',
      };
    }

    // Find segment with enough space, or allocate new one
    let segment = this.#segments.find((s) => s.buffer.byteLength - s.used >= size);

    if (!segment) {
      segment = this.#allocateSegment();
    }

    const offset = segment.used;
    segment.used += size;
    this.#totalAllocated += size;

    const virtualAddress =  (this.#addressTable).encode(segment.index, offset);

    return {
      virtualAddress,
      size,
      view: new Uint8Array(segment.buffer, offset, size),
      segmentIndex: segment.index,
      segmentOffset: offset,
      strategy: 'SEGMENTED',
    };
  }

  
  read(virtualAddress, length) {
    if (length === 0) {
      return new Uint8Array(0);
    }
    const { segmentIndex, offset } =  (this.#addressTable).decode(virtualAddress);
    const segment = this.#segments[segmentIndex];
    if (!segment) {
      throw new Error(
        `HeapManager has no allocated segment ${segmentIndex} for virtual address ${virtualAddress}.`
      );
    }
    return new Uint8Array(segment.buffer, offset, length);
  }

  
  write(virtualAddress, data) {
    const view = this.read(virtualAddress, data.length);
    view.set(data);
  }

  
  getBufferSlice(virtualAddress, length) {
    if (length === 0) {
      return new ArrayBuffer(0);
    }
    const { segmentIndex, offset } =  (this.#addressTable).decode(virtualAddress);
    const segment = this.#segments[segmentIndex];
    if (!segment) {
      throw new Error(
        `HeapManager has no allocated segment ${segmentIndex} for virtual address ${virtualAddress}.`
      );
    }
    return segment.buffer.slice(offset, offset + length);
  }

  
  getStats() {
    return {
      strategy: this.#strategy,
      totalAllocated: this.#totalAllocated,
      segmentCount: this.#segments.length,
      memory64HeapSize: 0,
    };
  }

  
  reset() {
    this.#segments = [];
    this.#totalAllocated = 0;
  }
}

// ============================================================================
// Singleton
// ============================================================================


let heapManagerInstance = null;


export function getHeapManager() {
  if (!heapManagerInstance) {
    heapManagerInstance = new HeapManager();
  }
  return heapManagerInstance;
}
