/**
 * Memory Capability Detection
 * Agent-A | Domain: memory/
 *
 * Detects runtime memory capabilities:
 * - Unified memory (Apple/AMD Strix)
 * - Segmented heap limits
 *
 * @module memory/capability
 */

import { UnifiedMemoryInfo } from './unified-detect.js';

/**
 * Memory strategy type.
 * `'MEMORY64'` is kept in the union for type compatibility and is never returned;
 * `getMemoryCapabilities()` always selects `'SEGMENTED'`.
 */
export type MemoryStrategy = 'MEMORY64' | 'SEGMENTED';

/**
 * Segmented heap limits
 */
export interface SegmentedLimits {
  /** Initial segment size in bytes to try first (not a pre-allocated proven maximum; smaller fallback sizes are tried on first real allocation if needed) */
  maxSegmentSize: number;
  recommendedSegments: number;
}

/**
 * Memory capabilities result
 */
export interface MemoryCapabilities {
  /** Always `false` (kept for compatibility; runtime always uses segmented ArrayBuffer heaps). */
  hasMemory64: boolean;
  /** GPU shares system RAM (Apple/Strix) */
  isUnifiedMemory: boolean;
  /** Details from unified-detect */
  unifiedMemoryInfo: UnifiedMemoryInfo;
  /** Always `null` (kept for compatibility). */
  maxHeapSize: number | null;
  /** Segmented heap limits (always populated by `getMemoryCapabilities()`). */
  segmentedLimits: SegmentedLimits | null;
  /** Always `'SEGMENTED'` (`'MEMORY64'` is never returned). */
  strategy: MemoryStrategy;
}

/**
 * Main capability detection - call this at init
 */
export function getMemoryCapabilities(): Promise<MemoryCapabilities>;
