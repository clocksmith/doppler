/**
 * Storage Config Schema
 *
 * Configuration for OPFS storage, quota management, and memory estimation.
 * These settings control how the system monitors disk space, estimates VRAM,
 * and aligns storage buffers.
 *
 * @module config/schema/storage
 */

/**
 * Configuration for OPFS quota monitoring.
 *
 * Controls thresholds for warning about low disk space and
 * the frequency of quota checks.
 */
export interface QuotaConfigSchema {
  /** Threshold in bytes below which space is considered low (warn user) */
  lowSpaceThresholdBytes: number;

  /** Threshold in bytes below which space is critical (block operations) */
  criticalSpaceThresholdBytes: number;
}

/** Default quota configuration */
export declare const DEFAULT_QUOTA_CONFIG: QuotaConfigSchema;

export type StorageBackendMode = 'auto' | 'opfs' | 'indexeddb' | 'memory';

export interface OpfsBackendConfigSchema {
  /** Use SyncAccessHandle when available (worker-only) */
  useSyncAccessHandle: boolean;
  /** Maximum concurrent OPFS handles */
  maxConcurrentHandles: number;
}

export interface IndexeddbBackendConfigSchema {
  /** IndexedDB database name */
  dbName: string;
  /** Object store for shard chunks */
  shardStore: string;
  /** Object store for manifest/tokenizer/meta */
  metaStore: string;
  /** Chunk size in bytes for shard storage */
  chunkSizeBytes: number;
}

export interface MemoryBackendConfigSchema {
  /** Max in-memory bytes for fallback storage */
  maxBytes: number;
}

export interface StorageStreamingConfigSchema {
  /** Target read chunk size in bytes */
  readChunkBytes: number;
  /** Maximum in-flight bytes across readers */
  maxInFlightBytes: number;
}

export interface StorageBackendConfigSchema {
  /** Requested backend (auto selects best available) */
  backend: StorageBackendMode;
  opfs: OpfsBackendConfigSchema;
  indexeddb: IndexeddbBackendConfigSchema;
  memory: MemoryBackendConfigSchema;
  streaming: StorageStreamingConfigSchema;
}

/** Default backend configuration */
export declare const DEFAULT_STORAGE_BACKEND_CONFIG: StorageBackendConfigSchema;

/**
 * Complete storage configuration schema.
 *
 * Combines quota monitoring and the storage backend.
 */
export interface StorageFullConfigSchema {
  quota: QuotaConfigSchema;
  backend: StorageBackendConfigSchema;
}

/** Default storage configuration */
export declare const DEFAULT_STORAGE_FULL_CONFIG: StorageFullConfigSchema;
