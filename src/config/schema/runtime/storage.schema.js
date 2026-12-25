import { MB } from './units.schema.js';

// =============================================================================
// Quota Config
// =============================================================================

export const DEFAULT_QUOTA_CONFIG = {
  lowSpaceThresholdBytes: 500 * MB,
  criticalSpaceThresholdBytes: 100 * MB,
};

// =============================================================================
// Storage Backend Config
// =============================================================================

export const DEFAULT_STORAGE_BACKEND_CONFIG = {
  backend: 'auto', // auto | opfs | indexeddb | memory
  opfs: {
    useSyncAccessHandle: false,
    maxConcurrentHandles: 2,
  },
  indexeddb: {
    dbName: 'doppler-models',
    shardStore: 'shards',
    metaStore: 'meta',
    chunkSizeBytes: 4 * MB,
  },
  memory: {
    maxBytes: 512 * MB, // cap for non-persistent fallback
  },
  streaming: {
    readChunkBytes: 4 * MB,
    maxInFlightBytes: 64 * MB,
  },
};

// =============================================================================
// Complete Storage Config
// =============================================================================

export const DEFAULT_STORAGE_FULL_CONFIG = {
  quota: DEFAULT_QUOTA_CONFIG,
  backend: DEFAULT_STORAGE_BACKEND_CONFIG,
};
