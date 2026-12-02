export declare const DEFAULT_BIND_GROUP_CACHE_ENTRIES: number;

export interface BindGroupCacheStats {
  entries: number;
  hits: number;
  misses: number;
  bypassed: number;
  resets: number;
}

/**
 * Content-keyed reuse of buffer-only bind groups. Descriptors with a non-buffer resource are
 * created directly and never stored. When the entry limit is reached the cache starts again
 * empty.
 */
export declare class BindGroupCache {
  constructor(options?: { maxEntries?: number });
  resolve(
    descriptor: GPUBindGroupDescriptor,
    create: (descriptor: GPUBindGroupDescriptor) => GPUBindGroup
  ): GPUBindGroup;
  getStats(): BindGroupCacheStats;
  clear(): void;
}
