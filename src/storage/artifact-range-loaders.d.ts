import type {
  CreateArtifactStorageContextOptions,
  ArtifactStorageContext,
  StorageHttpRangeBlockCacheInfo,
  StorageTelemetryCollector,
} from './artifact-storage-context.js';

export function createStorageTelemetry(options?: {
  httpTransport?: { rangeBlockCache: StorageHttpRangeBlockCacheInfo } | null;
}): StorageTelemetryCollector;

export function createArtifactRangeLoaders(options: {
  shardSources: Array<{ path: string; size: number }>;
  readRange: CreateArtifactStorageContextOptions['readRange'];
  readInto: CreateArtifactStorageContextOptions['readInto'] | null;
  streamRange?: CreateArtifactStorageContextOptions['streamRange'] | null;
  ensureVerifiedSource: (path: string) => Promise<void>;
  readRetainedRange: (index: number, start: number, length: number, missBytes?: number) => Promise<ArrayBuffer | null>;
  /** Optional borrowed read-only zero-copy retained view for internal loadShardRangeInto and opt-in borrowRetainedView streams. */
  readRetainedRangeView?: ((index: number, start: number, length: number, missBytes?: number) => Promise<Uint8Array | null>) | null;
  telemetry?: StorageTelemetryCollector | null;
  defaultStreamChunkBytes?: number;
}): Pick<ArtifactStorageContext, 'loadShardRange' | 'loadShardRangeInto' | 'streamShardRange'>;

export function listReadAheadShards(
  tensors: Record<string, { role?: string; shard?: number; spans?: Array<{ shardIndex: number }> }> | null | undefined
): number[] | null;

export interface RetainedShardSource { path: string; size: number }

export function createRetainedSources<T extends RetainedShardSource>(options: {
  shardSources: T[];
  readVerifiedSource: (descriptor: T, origin?: 'prefetch' | 'demand') => Promise<ArrayBuffer>;
  /** Shared with the whole-source verifier: one entry per shard that is verified or being verified. */
  verifiedSourceTasks: Map<string, Promise<void>>;
  /** Zero keeps nothing. */
  maxBytes: number;
  /** Ascending shard indices worth fetching early; null means every shard. */
  readAhead?: number[] | null;
  /** Speculatively fetch upcoming shards ahead of demand without evicting. Defaults to true; set false for demand-only retention. */
  readAheadEnabled?: boolean;
  telemetry?: StorageTelemetryCollector | null;
  onMarkDemanded?: ((path: string) => void) | null;
  onRelease?: (() => string[] | void) | null;
}): {
  startReadAhead: () => void;
  readRetainedRange: (index: number, start: number, length: number, missBytes?: number) => Promise<ArrayBuffer | null>;
  /** Borrowed read-only zero-copy Uint8Array view into the retained ArrayBuffer; callers must not mutate or transfer/detach its buffer. */
  readRetainedRangeView: (index: number, start: number, length: number, missBytes?: number) => Promise<Uint8Array | null>;
  releaseRetainedSources: () => void;
};

export function listUnreadableShards(
  shardSources: RetainedShardSource[],
  readRange: CreateArtifactStorageContextOptions['readRange'],
  telemetry?: StorageTelemetryCollector | null
): Promise<string[]>;
