import type { CompactLayerStats, RoutedExpertCacheOptions, RoutedExpertWeights } from './routed-expert-cache.js';
import type { RoutedExpertBankPlan } from './routed-expert-plan.js';
import type { RoutedExpertCounters } from './routed-expert-source.js';
export interface CompactExpertCacheOptions extends RoutedExpertCacheOptions {
  compactLayerCount: number;
  /** Queue-ordered owned copy; true means all expert planes have been enqueued. */
  copyCachedExpert?: (plan: RoutedExpertBankPlan, expert: number, planes: ReadonlyMap<string, GPUBuffer>, slot: number, signal: AbortSignal) => boolean;
  /** Queue-ordered batched owned copy; returns items that missed and must be read from storage. */
  copyCachedExperts?: (plan: RoutedExpertBankPlan, items: ReadonlyArray<{ expert: number; slot: number }>, planes: ReadonlyMap<string, GPUBuffer>, signal: AbortSignal) => Array<{ expert: number; slot: number }>;
  /** Authenticated borrowed bytes are valid only through this awaited callback. */
  rememberExpert?: (plan: RoutedExpertBankPlan, expert: number, bytes: Uint8Array, signal: AbortSignal) => Promise<void>;
  /** Total GPU bytes promised to lazy cache pools/L2 that the staging ring must not consume. */
  reservedCacheGpuBytes?: number;
  /** Staging bytes reserved for peer mapped writers (e.g. host L2 admission). */
  reservedStagingBytes?: number;
  /** Live staging bytes currently held outside CompactExpertCache. */
  externalStagingBytes?: () => number;
}
export declare function compactExpertCapacity(plan: RoutedExpertBankPlan, options: Pick<CompactExpertCacheOptions, 'device' | 'policy' | 'compactLayerCount'>): number;
export declare class CompactExpertCache {
  constructor(options: CompactExpertCacheOptions, stats: RoutedExpertCounters);
  prepare(plan: RoutedExpertBankPlan, ids: number[], signal: AbortSignal, residentPlanes?: ReadonlyMap<string, GPUBuffer> | null): Promise<RoutedExpertWeights>;
  getResidentSlots(layer: number, ids: number[]): Map<number, number>;
  encodeResidentCopies(plan: RoutedExpertBankPlan, slots: ReadonlyMap<number, number>,
    destinations: ReadonlyMap<string, GPUBuffer>, encoder: GPUCommandEncoder): void;
  clearStaging(): void;
  hasLayer(layer: number): boolean;
  readonly residentBytes: number;
  readonly stagingRingBytes: number;
  getStats(): { cacheBytes: number; workingBytes: number; experts: number; compactLayers: Record<string, CompactLayerStats & { capacity: number }> };
  destroy(): Promise<void>;
}

export interface CompactExpertPool {
  stats: CompactLayerStats;
  capacity: number;
  planes: Map<string, GPUBuffer>;
  map: GPUBuffer;
  entries: Map<number, number>;
  free: number[];
}
