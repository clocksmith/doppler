/**
 * Memory Limits Config Schema
 *
 * Configuration for memory capability detection and segmented heap management.
 * These settings control segment sizing, allocation fallbacks, address space,
 * and emulated storage budgets.
 *
 * @module config/schema/memory-limits
 */

/**
 * Legacy heap size testing configuration (kept for schema compatibility; unread).
 */
export interface HeapTestingConfigSchema {
  /** @deprecated Kept for compatibility; unread and has no effect. */
  heapTestSizes: number[];

  /** @deprecated Kept for compatibility; unread and has no effect. */
  fallbackMaxHeapBytes: number;
}

/** Default heap testing configuration */
export declare const DEFAULT_HEAP_TESTING_CONFIG: HeapTestingConfigSchema;

/**
 * Configuration for segment size testing.
 *
 * Controls the sizes considered when sizing ArrayBuffer segments
 * for segmented heap mode.
 */
export interface SegmentTestingConfigSchema {
  /** Preferred segment sizes, in descending order (bytes) */
  segmentTestSizes: number[];

  /** Safe segment size to use as default (bytes) */
  safeSegmentSizeBytes: number;
}

/** Default segment testing configuration */
export declare const DEFAULT_SEGMENT_TESTING_CONFIG: SegmentTestingConfigSchema;

/**
 * Configuration for virtual address space.
 *
 * Controls the target address space size used to calculate
 * recommended segment count.
 */
export interface AddressSpaceConfigSchema {
  /** Target virtual address space size (bytes) */
  targetAddressSpaceBytes: number;
}

/** Default address space configuration */
export declare const DEFAULT_ADDRESS_SPACE_CONFIG: AddressSpaceConfigSchema;

/**
 * Configuration for segment allocation.
 *
 * Controls fallback behavior when segment allocation fails.
 */
export interface SegmentAllocationConfigSchema {
  /** @deprecated Kept for compatibility; unread and has no effect. */
  fallbackSegmentSizeBytes: number;

  /** Fallback sizes to try when segment allocation fails, in descending order (bytes) */
  segmentFallbackSizes: number[];
}

/** Default segment allocation configuration */
export declare const DEFAULT_SEGMENT_ALLOCATION_CONFIG: SegmentAllocationConfigSchema;

/**
 * Configuration for emulated storage budgets.
 *
 * Controls default VRAM and RAM budgets for the EmulatedVramStore
 * tiered storage system.
 */
export interface EmulatedStorageConfigSchema {
  /** Default VRAM budget (bytes) */
  vramBudgetBytes: number;

  /** Default RAM budget (bytes) */
  ramBudgetBytes: number;
}

/** Default emulated storage configuration */
export declare const DEFAULT_EMULATED_STORAGE_CONFIG: EmulatedStorageConfigSchema;

/**
 * Complete memory limits configuration schema.
 *
 * Combines heap testing, segment testing, address space,
 * segment allocation, and emulated storage settings.
 */
export interface MemoryLimitsConfigSchema {
  heapTesting: HeapTestingConfigSchema;
  segmentTesting: SegmentTestingConfigSchema;
  addressSpace: AddressSpaceConfigSchema;
  segmentAllocation: SegmentAllocationConfigSchema;
  emulatedStorage: EmulatedStorageConfigSchema;
}

/** Default memory limits configuration */
export declare const DEFAULT_MEMORY_LIMITS_CONFIG: MemoryLimitsConfigSchema;
