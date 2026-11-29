import type { KVCache } from './base.js';
import type { MixedGeometryKVCache } from './mixed-geometry.js';
export function copyKVCacheState(
  target: KVCache | MixedGeometryKVCache,
  source: KVCache | MixedGeometryKVCache
): Promise<void>;
