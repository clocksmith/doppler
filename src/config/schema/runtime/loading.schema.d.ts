/**
 * Loading Config Schema Definitions
 *
 * Configuration for model loading behavior: shard caching, memory management,
 * and storage settings. These values were previously hardcoded across the codebase.
 *
 * @module config/schema/loading
 */

import type { DistributionConfigSchema } from './distribution.schema.js';
import type { StorageFullConfigSchema } from './storage.schema.js';

/**
 * Default Q4K layout when manifest doesn't specify one (backwards compatibility).
 * 'row' = row-wise layout, compatible with fused Q4K kernels
 * 'col' = column-wise layout, requires dequantization
 */
export declare const DEFAULT_Q4K_LAYOUT: 'row';

/**
 * Configuration for the shard LRU cache.
 *
 * The cache stores recently-used model shards to avoid redundant disk/network reads.
 * Different loading scenarios need different cache sizes:
 * - OPFS (disk): Small cache (2 shards) since disk reads are fast
 * - Network: Large cache (16 shards) to avoid re-fetching over network
 * - MoE: Dynamic sizing based on experts per token
 */
export interface ShardCacheConfigSchema {
  /** Max entries when loading from OPFS (disk reads are fast) */
  opfsEntries: number;

  /** Max entries when loading from network (avoid re-fetching) */
  networkEntries: number;

  /** Max entries for MoE models (caps the dynamic formula) */
  moeMaxEntries: number;

  /** Verify shard hashes when loading into cache */
  verifyHashes: boolean;

  /** Max concurrent shard loads (0 = unlimited) */
  maxConcurrentLoads: number;

  /** Coalesced range-fetch block size in bytes (0 = disabled) */
  rangeCacheBlockBytes: number;

  /** Maximum resident bytes for coalesced range-fetch blocks (0 = disabled) */
  rangeCacheMaxBytes: number;

  /** Minimum requested range size that may use coalesced range-fetch blocks */
  rangeCacheMinBytes: number;

  /** Maximum source bytes buffered for serialized whole-shard verification; 0 keeps incremental verification. Larger shards stream. */
  verificationBufferBytes: number;
  /** Verified HTTP shard bytes kept in memory while a model loads, so each shard downloads once. */
  retainedVerifiedBytes: number;
  /** Speculatively fetch the next shard ahead of demand when retaining verified shards; defaults to true. */
  retainedReadAhead: boolean;
}

export declare function resolveShardVerificationBufferBytes(value: unknown): number;
export declare function resolveShardRetainedReadAhead(value: unknown): boolean;

/** Default shard cache configuration */
export declare const DEFAULT_SHARD_CACHE_CONFIG: ShardCacheConfigSchema;

/**
 * Configuration for memory management during model loading.
 *
 * Controls when to flush caches and GPU queues to manage memory pressure.
 */
export interface LoaderMemoryBudgetConfigSchema {
  /** Enable resident-memory fail-closed protection during loading */
  enabled: boolean;

  /** Absolute resident-memory cap in bytes (null = derive from system memory) */
  maxResidentBytes: number | null;

  /** Fraction of system memory to allow when deriving maxResidentBytes (null = disabled) */
  systemMemoryFraction: number | null;

  /** Bytes to reserve for the OS and sibling processes when deriving maxResidentBytes */
  reserveBytes: number;

  /** Minimum derived resident-memory budget in bytes */
  minimumBudgetBytes: number;
}

/** Default loader memory budget configuration */
export declare const DEFAULT_LOADER_MEMORY_BUDGET_CONFIG: LoaderMemoryBudgetConfigSchema;

/**
 * Configuration for memory management during model loading.
 *
 * Controls when to flush caches and GPU queues to manage memory pressure.
 */
export interface MemoryManagementConfigSchema {
  /** Flush shard cache every N layers during loading */
  flushIntervalLayers: number;

  /** Flush shard cache when it exceeds this size in bytes */
  flushThresholdBytes: number;

  /** Flush GPU queue every N layers (releases Chrome staging memory) */
  gpuQueueFlushLayers: number;

  /** Log memory stats every N milliseconds during loading */
  logIntervalMs: number;

  /** Resident-memory admission and fail-closed budget */
  budget: LoaderMemoryBudgetConfigSchema;
}

/** Default memory management configuration */
export declare const DEFAULT_MEMORY_MANAGEMENT_CONFIG: MemoryManagementConfigSchema;

/**
 * Configuration for speculative shard prefetching across layers.
 */
export interface PrefetchConfigSchema {
  /** Enable prefetching of upcoming layer shards */
  enabled: boolean;

  /** Number of layers ahead to prefetch */
  layersAhead: number;

  /** Max shards to prefetch per layer step (0 = no limit) */
  maxShards: number;

  /** Allow whole-shard prefetch when a custom range loader is present */
  allowRangeLoaderPrefetch: boolean;
}

/** Default prefetch configuration */
export declare const DEFAULT_PREFETCH_CONFIG: PrefetchConfigSchema;

/**
 * Configuration for OPFS directory paths.
 *
 * Note: This is distinct from StorageFullConfigSchema (in storage.schema.js)
 * which handles quota, VRAM estimation, and alignment settings.
 */
export interface OpfsPathConfigSchema {
  /** Root directory name in OPFS for model storage */
  opfsRootDir: string;
}

/** Default OPFS path configuration */
export declare const DEFAULT_OPFS_PATH_CONFIG: OpfsPathConfigSchema;

/**
 * Configuration for the MoE expert LRU cache.
 *
 * Controls how much VRAM is allocated for caching expert weights.
 */
export interface ExpertCacheConfigSchema {
  /** Default maximum cache size in bytes */
  defaultSizeBytes: number;

  /** Maximum percentage of adapter's maxBufferSize to use (0-1) */
  maxBufferPercentage: number;

  /** Fallback maxBufferSize when adapter limits are unavailable */
  maxBufferFallbackBytes: number;

  /** Watermark ratio (0-1) that triggers eager eviction before hard limit */
  evictionHighWatermark: number;

  /** Target ratio (0-1) after emergency trim when over max size */
  emergencyTrimToRatio: number;

  /** GPT-OSS packed expert pager controls */
  gptOssPager: {
    enabled: boolean;
    maxResidentLayers: number;
  };
  /** Explicit bounded Qwen packed-bank paging; requires immediate on-demand execution. */
  qwen35Pager: Qwen35PagerConfig;
  /** Inkling 2 experts in shared slots, read when a step routes to them. */
  inkling2Pool: Inkling2PoolConfig;
  /** Selected packed ranges, with unchanged logical expert addresses and bounded residency. */
  qwen35Routed: Qwen35RoutedConfig;
}

export interface Qwen35RoutedConfig {
  enabled: boolean;
  storageMode: 'payload-copy' | 'compact-decode' | 'tiered-compact';
  /** Persistent mapped model bytes count against cacheBytes and the device API ceiling.
   * Active mapped writers additionally count against stagingBytes. */
  tiered: { residentLayers: number[]; parkedLayers: number[]; mappedCacheBytes: number; mappedProtectedShare: number } | null;
  /** Null uses equal quotas; explicit original-layer byte quotas include source maps and sum to at most cacheBytes. */
  compactLayerBytes: Record<string, number> | null;
  /** Zero retires pools on prefill; positive reserves transient bytes inside cacheBytes and preserves compact pools. */
  compactPrefillBytes: number;
  /** Copy resident compact slots into full prefill banks; preserves decode retention. */
  compactPrefillReuse: 'none' | 'resident-gpu';
  /** Seed the first complete prefill selection into compact slots by observed frequency, then recency. */
  prefillCompactAdmission: 'none' | 'selected-frequency-first';
  /** Generic expert-parallel uses scratch; lease-parallel schedules planes;
   * expert-lease-batch requires one bounded owned batch for all expert planes. */
  /** Maximum experts per owned acquisition; legacy omission retains one. */
  expertBatchSize?: number;
  sourceReadMode: 'plane-serial' | 'expert-parallel' | 'lease-parallel' | 'expert-lease-batch';
  /** Write authenticated source ranges to their logical working-bank offsets without temporary expert buffers. */
  prefillUploadMode: 'expert-copy' | 'direct-bank';
  /** 'mapped' stages already verified expert ranges in mapped upload buffers instead of queue.writeBuffer. Omission means 'queue'. */
  uploadStaging?: 'queue' | 'mapped';
  /** When first-time expert bytes are verified: before they reach a model buffer (default), or, with mapped
   * staging in a resident partition step, before that step's output is released. */
  uploadVerification?: 'before-upload' | 'before-release';
  /** LFU retains causal lifetime counts until unload; LRU remains the default. */
  evictionPolicy: 'lru' | 'lfu';
  cacheBytes: number;
  /** Bounded assembled expert payloads in host memory; zero disables. Separate from the GPU budget. */
  hostCacheBytes: number;
  /** Retain all requested payloads, or admit only after a second source read. */
  hostCacheAdmission: 'all' | 'repeat-read';
  /** Decode-only protects retained host payloads from prefill misses; hits remain usable. */
  hostCacheAdmissionPhase: 'all' | 'decode';
  /** Total payload plus assembled-range capacity across concurrent readers. Backend/driver caches are separate. */
  stagingBytes: number;
  readConcurrency: number;
  routeChunkTokens: number;
  /** This process's accounted GPU allocations; not a claim about system-wide VRAM. */
  gpuBudgetBytes: number;
  reserveBytes: number;
}
export declare function validateQwen35RoutedConfig(config: unknown): Qwen35RoutedConfig;

export interface Inkling2PoolConfig {
  enabled: boolean;
  /** GPU bytes for resident experts, shared between the model's expert formats by size. */
  cacheBytes: number;
  /** Experts read at the same time within one step. */
  readConcurrency: number;
}
export declare function validateInkling2PoolConfig(config: unknown): Inkling2PoolConfig;

export interface Qwen35PagerConfig {
  enabled: boolean;
  maxResidentLayers: number;
}
export declare function validateQwen35PagerConfig(config: unknown): Qwen35PagerConfig;

/** Default expert cache configuration */
export declare const DEFAULT_EXPERT_CACHE_CONFIG: ExpertCacheConfigSchema & {
  qwen35Routed: Qwen35RoutedConfig & { expertBatchSize: number };
};

export interface ExpertPreparationConfigSchema {
  /** On-demand preserves deferred loading; eager-resident prepares supported packed banks before readiness. */
  mode: 'on-demand' | 'eager-resident';
  /** When true with eager-resident, prepare each layer's expert bank immediately after loading that layer. */
  interleaveWithLayers?: boolean;
}

export declare const DEFAULT_EXPERT_PREPARATION_CONFIG: Required<ExpertPreparationConfigSchema>;
export declare function validateExpertPreparationConfig(config: unknown): Required<ExpertPreparationConfigSchema>;

/**
 * Complete loading configuration schema.
 *
 * Controls all aspects of model loading behavior.
 */
export interface LoadingConfigSchema {
  /** OPFS quota, VRAM estimation, alignment */
  storage: StorageFullConfigSchema;
  /** Network/download settings */
  distribution: DistributionConfigSchema;
  shardCache: ShardCacheConfigSchema;
  memoryManagement: MemoryManagementConfigSchema;
  prefetch: PrefetchConfigSchema;
  opfsPath: OpfsPathConfigSchema;
  expertCache: ExpertCacheConfigSchema;
  expertPreparation: ExpertPreparationConfigSchema;
  /** Allow F16->F32 upcast for non-matmul weights (norms, softcap) */
  allowF32UpcastNonMatmul: boolean;
}

/** Default loading configuration */
export declare const DEFAULT_LOADING_CONFIG: LoadingConfigSchema;
