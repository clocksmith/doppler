import type { RDRRManifest } from '../formats/rdrr/types.js';
import type { SourceRuntimeShardSource } from '../formats/source-runtime.js';
import type { SourceStorageContext } from './source-storage-context.js';

export interface StorageLogicalIoCounters {
  readonly preflightReadCount: number;
  readonly preflightReadBytes: number;
  readonly loadShardDirectVerifyCount: number;
  readonly loadShardDirectVerifyBytes: number;
  readonly retainedVerifyReadCount: number;
  readonly retainedVerifyReadBytes: number;
  readonly bufferedVerifyReadCount: number;
  readonly bufferedVerifyReadBytes: number;
  readonly streamVerifyCount: number;
  readonly streamVerifyBytes: number;
  readonly fallbackRangeReadCount: number;
  readonly fallbackRangeReadBytes: number;
  readonly fallbackReadIntoCount: number;
  readonly fallbackReadIntoBytes: number;
  readonly fallbackStreamRemainderCount: number;
  readonly fallbackStreamRemainderBytes: number;
  readonly failedVerifyCount: number;
  readonly failedReadCount: number;
}

export interface StorageRetainedCounters {
  readonly firstDemandShards: number;
  readonly firstDemandBytes: number;
  readonly prefetchIssuedShards: number;
  readonly prefetchIssuedBytes: number;
  readonly prefetchDemandedShards: number;
  readonly prefetchDemandedBytes: number;
  readonly verifiedRetainedShards: number;
  readonly verifiedRetainedBytes: number;
  readonly failedRetainedShards: number;
  readonly failedRetainedBytes: number;
  readonly retainedHitCount: number;
  readonly retainedHitBytes: number;
  readonly repeatedRangeCount: number;
  readonly repeatedRangeBytes: number;
  readonly evictedBeforeDemandShards: number;
  readonly evictedBeforeDemandBytes: number;
  readonly evictedPartiallyReadShards: number;
  readonly evictedPartiallyReadUnreadBytes: number;
  readonly evictedUnknownCoverageShards: number;
  readonly evictedInFlightShards: number;
  readonly evictedInFlightBytes: number;
  readonly unreadExhaustedDropShards: number;
  readonly prematureUnreadDropShards: number;
  readonly prematureUnreadDropUniqueUnreadBytes: number;
  readonly unreadExhaustedUnknownCoverageShards: number;
  readonly unusedPrefetchShards: number;
  readonly unusedPrefetchBytes: number;
  readonly releasedPartiallyReadShards: number;
  readonly releasedPartiallyReadUnreadBytes: number;
  readonly releasedUnknownCoverageShards: number;
  readonly releasedInFlightShards: number;
  readonly releasedInFlightBytes: number;
  readonly retainedMissAfterEvictionCount: number;
  readonly retainedMissAfterEvictionBytes: number;
  readonly retainedMissAfterFullReadCount: number;
  readonly retainedMissAfterFullReadBytes: number;
  readonly retainedMissAfterPrematureDropCount: number;
  readonly retainedMissAfterPrematureDropBytes: number;
  readonly retainedMissAfterUnknownDropCount: number;
  readonly retainedMissAfterUnknownDropBytes: number;
  readonly retainedMissAfterReleaseCount: number;
  readonly retainedMissAfterReleaseBytes: number;
  readonly unretainedRangeReadCount: number;
  readonly unretainedRangeReadBytes: number;
  readonly intervalTrackingTruncations: number;
}

export interface StorageRetainedGauges {
  readonly reservedBytes: number;
  readonly reservedShards: number;
  readonly residentBytes: number;
  readonly residentShards: number;
  readonly inFlightCount: number;
  readonly inFlightBytes: number;
  readonly peakReservedBytes: number;
  readonly peakReservedShards: number;
  readonly peakResidentBytes: number;
  readonly peakResidentShards: number;
  readonly pendingUnusedPrefetchShards: number;
  readonly pendingUnusedPrefetchBytes: number;
  readonly released: boolean;
}

export interface StorageHttpTransportCounters {
  readonly requestsIssued: number;
  readonly preflightRequestsIssued: number;
  readonly dataRequestsIssued: number;
  readonly requestedBytes: number;
  readonly responsesCompleted: number;
  readonly rawBodyBytesReceived: number;
  readonly partial206Responses: number;
  readonly partial206BodyBytes: number;
  readonly ignoredRange200Responses: number;
  readonly ignoredRange200BodyBytes: number;
  readonly full200Responses: number;
  readonly full200BodyBytes: number;
  readonly failedRequests: number;
  readonly workerVerifiedRequests: number;
  readonly workerVerifiedBytes: number;
  readonly workerFallbackRequests: number;
}

export interface StorageHttpRangeBlockCacheInfo {
  readonly enabled: boolean;
  readonly blockBytes: number;
  readonly maxBytes: number;
  readonly minBytes: number;
}

export interface StorageTelemetrySnapshot {
  readonly schemaVersion: 1;
  readonly logicalIo: {
    readonly counters: StorageLogicalIoCounters;
    readonly gauges: { readonly pendingOps: number };
  };
  readonly retained: {
    readonly counters: StorageRetainedCounters;
    readonly gauges: StorageRetainedGauges;
  };
  readonly httpTransport: {
    readonly scope: 'shard-fetch-only';
    readonly cacheMode: 'no-store';
    readonly rangeBlockCache: StorageHttpRangeBlockCacheInfo;
    readonly counters: StorageHttpTransportCounters;
    readonly gauges: {
      readonly pendingRequests: number;
      readonly workerLimit: number;
      readonly peakWorkerInFlight: number;
    };
  } | null;
}

export interface StorageHttpTelemetryHooks {
  onStart: (requestedBytes: number, isPreflight: boolean) => void;
  onComplete: (status: number, hasRange: boolean, rawBodyBytes: number) => void;
  onError: () => void;
  onCancel?: () => void;
  onWorkerVerified?: (verifiedBytes: number) => void;
  onWorkerFallback?: () => void;
  onWorkerPoolInit?: (limit: number) => void;
  onWorkerActive?: (active: number) => void;
}

export interface StorageTelemetryCollector {
  logicalCounters: { -readonly [K in keyof StorageLogicalIoCounters]: number };
  logicalGauges: { pendingOps: number };
  retainedCounters: { -readonly [K in keyof StorageRetainedCounters]: number };
  retainedGauges: { -readonly [K in keyof StorageRetainedGauges]: StorageRetainedGauges[K] };
  setPendingUnusedReader: (reader: () => {
    pendingUnusedPrefetchShards: number;
    pendingUnusedPrefetchBytes: number;
  }) => void;
  httpHooks: StorageHttpTelemetryHooks | null;
  getSnapshot: () => StorageTelemetrySnapshot;
}

export declare const ARTIFACT_FORMAT_RDRR: 'rdrr';
export declare const ARTIFACT_FORMAT_DIRECT_SOURCE: 'direct-source';

export type ArtifactFormat = typeof ARTIFACT_FORMAT_RDRR | typeof ARTIFACT_FORMAT_DIRECT_SOURCE;

/** Canonical RDRR path, size, and digest normalization used by storage readers. */
export declare function buildRDRRShardSources(manifest: RDRRManifest): Array<{
  index: number;
  path: string;
  size: number;
  hash: string | null;
  hashAlgorithm: 'sha256' | 'blake3';
}>;

export interface CreateArtifactStorageContextOptions {
  manifest: RDRRManifest;
  expectedFormat?: ArtifactFormat | null;
  shardSources?: SourceRuntimeShardSource[] | null;
  readRange: (
    path: string,
    offset: number,
    length: number | null
  ) => Promise<ArrayBuffer | Uint8Array>;
  /** Caller-owned range destination for either artifact format; authenticated by the supplied host reader. */
  readInto?: (path: string, offset: number, destination: Uint8Array) => Promise<number>;
  streamRange?: (
    path: string,
    offset: number,
    length: number,
    options?: { chunkBytes?: number }
  ) => AsyncIterable<ArrayBuffer | Uint8Array>;
  readText?: (path: string) => Promise<string | Record<string, unknown> | null | undefined>;
  readBinary?: (path: string) => Promise<ArrayBuffer | Uint8Array | null | undefined>;
  close?: (() => Promise<void>) | null;
  tokenizerJsonPath?: string | null;
  tokenizerModelPath?: string | null;
  tensorsJsonPath?: string | null;
  verifyHashes?: boolean;
  hashesTrusted?: boolean;
  /** Direct-source reads are authenticated by the supplied host reader; skips only whole-source scans. */
  sourceHashesTrusted?: boolean;
  verificationBufferBytes?: number;
  /** Keep whole verified RDRR shards in memory, up to this many bytes, and serve ranges from them. */
  retainedVerifiedBytes?: number;
  /** Speculatively fetch the next shard ahead of demand. Defaults to true; pass false for demand-only retention. */
  retainedReadAhead?: boolean;
  /** Optional internal preflight range reader to distinguish preflight probes from data reads. */
  preflightReadRange?: CreateArtifactStorageContextOptions['readRange'] | null;
  /** Optional internal telemetry collector shared with transport wrappers. */
  telemetry?: StorageTelemetryCollector | null;
  /** Optional internal off-main-thread verified shard reader for retained SHA-256 shards. */
  readVerifiedSourceWorker?: ((
    descriptor: { index: number; path: string; size: number; hash: string | null; hashAlgorithm: 'sha256' | 'blake3' },
    expectedHash: string,
    origin: 'prefetch' | 'demand'
  ) => Promise<ArrayBuffer> | null) | null;
  /** Optional internal hook invoked when a prefetched shard is promoted to demand. */
  onMarkDemanded?: ((path: string) => void) | null;
  /** Optional internal hook invoked when retained sources are released; returns synchronously canceled paths. */
  onReleaseRetained?: (() => string[] | void) | null;
}

export interface ArtifactStorageContext extends SourceStorageContext {
  preflight?: () => Promise<void>;
  loadAuxiliaryFile: ((path: string) => Promise<ArrayBuffer | null>) | null;
  /** Start fetching and checking the first shard a text load needs; a failure surfaces on its first read. */
  startReadAhead?: () => void;
  /** Free verified shard bytes kept by retainedVerifiedBytes; later ranges read from the source again. */
  releaseRetainedSources?: () => void;
  /** Read-only snapshot of logical I/O, retained-source counters/gauges, and optional shard HTTP transport. */
  getStorageTelemetry?: () => StorageTelemetrySnapshot;
  /** True when the bytes behind this context were already verified (for example a verified OPFS download). */
  hashesTrusted?: boolean;
}

export interface CreateNodeFileArtifactStorageContextOptions {
  /** Defaults to true. Pass false explicitly to skip shard digest verification. */
  verifyHashes?: boolean;
  verificationBufferBytes?: number;
  /** Keep whole verified shards in memory, up to this many bytes, and serve ranges from them. */
  retainedVerifiedBytes?: number;
  /** Speculatively fetch the next shard ahead of demand. Defaults to true; pass false for demand-only retention. */
  retainedReadAhead?: boolean;
}

export interface CreateHttpArtifactStorageContextOptions {
  /** Defaults to true. Pass false explicitly to skip shard digest verification. */
  verifyHashes?: boolean;
  verificationBufferBytes?: number;
  /** Keep whole verified shards in memory, up to this many bytes, and serve ranges from them. */
  retainedVerifiedBytes?: number;
  /** Speculatively fetch the next shard ahead of demand. Defaults to true; pass false for demand-only retention. */
  retainedReadAhead?: boolean;
  rangeCacheBlockBytes?: number;
  rangeCacheMaxBytes?: number;
  rangeCacheMinBytes?: number;
  /** Optional test/host override for the HTTP verified-shard worker factory. */
  workerSpawn?: () => Worker;
  /** Optional test/host override for the bounded HTTP verified-shard worker count. */
  workerMaxCount?: number;
}

export interface CreateOpfsArtifactStorageContextOptions {
  opfsRootDir: string;
  useSyncAccessHandle: boolean;
  maxConcurrentHandles: number;
  verifyHashes?: boolean;
  hashesTrusted?: boolean;
  retainedVerifiedBytes?: number;
  retainedReadAhead?: boolean;
}

export declare function getArtifactFormat(
  manifest: RDRRManifest | Record<string, unknown> | null | undefined
): ArtifactFormat | null;

export declare function createArtifactStorageContext(
  options: CreateArtifactStorageContextOptions
): ArtifactStorageContext;

export declare function createNodeFileArtifactStorageContext(
  baseUrl: string | null | undefined,
  manifest: RDRRManifest,
  options?: CreateNodeFileArtifactStorageContextOptions
): ArtifactStorageContext | null;

export declare function createOpfsArtifactStorageContext(
  modelId: string,
  manifest: RDRRManifest,
  options: CreateOpfsArtifactStorageContextOptions
): Promise<ArtifactStorageContext>;

export declare function createHttpArtifactStorageContext(
  baseUrl: string | null | undefined,
  manifest: RDRRManifest,
  options?: CreateHttpArtifactStorageContextOptions
): ArtifactStorageContext | null;
