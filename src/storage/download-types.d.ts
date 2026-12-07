/**
 * Download Types
 *
 * Type definitions for the resumable model downloader.
 *
 * @module storage/download-types
 */

import type { RDRRManifest } from '../formats/rdrr/types.js';

/**
 * Download progress information
 */
export interface DownloadProgress {
  modelId: string;
  manifest?: RDRRManifest;
  totalShards: number;
  completedShards: number;
  totalBytes: number;
  downloadedBytes: number;
  percent: number;
  status: DownloadStatus;
  currentShard: number | null;
  speed: number;
  lastSource?: 'cache' | 'p2p' | 'http' | 'unknown' | null;
  lastSourcePath?: string | null;
  sourceStats?: {
    cache: number;
    p2p: number;
    http: number;
    unknown: number;
  };
  stage?: string;
}

/**
 * Shard download progress
 */
export interface ShardProgress {
  shardIndex: number;
  receivedBytes: number;
  totalBytes: number;
  percent: number;
}

/**
 * Download status values
 */
export type DownloadStatus = 'downloading' | 'paused' | 'completed' | 'error';

/**
 * Persisted download state
 */
export interface DownloadState {
  modelId: string;
  baseUrl: string;
  manifestUrl?: string;
  expectedManifestHash?: string | null;
  manifest: RDRRManifest;
  manifestVersionSet?: string;
  completedShards: Set<number>;
  sourceStats?: {
    cache: number;
    p2p: number;
    http: number;
    unknown: number;
  };
  lastSource?: string | null;
  lastSourcePath?: string | null;
  startTime: number;
  status: DownloadStatus;
  error?: string;
}

/**
 * Serializable download state for IndexedDB
 */
export interface SerializedDownloadState {
  modelId: string;
  baseUrl: string;
  manifestUrl?: string;
  expectedManifestHash?: string | null;
  manifest: RDRRManifest;
  manifestVersionSet?: string;
  completedShards: number[];
  sourceStats?: {
    cache: number;
    p2p: number;
    http: number;
    unknown: number;
  };
  lastSource?: string | null;
  lastSourcePath?: string | null;
  startTime: number;
  status: DownloadStatus;
  error?: string;
}

/**
 * Download options
 */
export interface DownloadOptions {
  /** Separate metadata URL. Requires expectedManifestHash; artifact URLs keep using baseUrl. */
  manifestUrl?: string;
  expectedManifestHash?: import('./download/integrity.js').ExpectedManifestHash;
  transport?: import('./distribution-transport.js').ShardTransport;
  concurrency?: number;
  requestPersist?: boolean;
  modelId?: string;
  signal?: AbortSignal;
  /** Non-persistent opt-in to bypass advisory navigator.storage.estimate() caps. */
  allowAdvisoryQuotaBypass?: boolean;
  /** Explicit ceiling in bytes enforced whenever allowAdvisoryQuotaBypass is true. */
  maxAuthorizedBytes?: number;
}

/**
 * Retry policy configuration
 */
export interface RetryPolicy {
  maxRetries: number;
  backoffMs: number;
  backoffMultiplier: number;
}

/**
 * Download need check result
 */
export interface DownloadNeededResult {
  needed: boolean;
  reason: string;
  missingShards: number[];
}

/**
 * Active download tracking
 */
export interface ActiveDownload {
  state: DownloadState;
  abortController: AbortController;
  promise?: Promise<boolean>;
}

/**
 * Speed tracking helper
 */
export interface SpeedTracker {
  lastBytes: number;
  lastTime: number;
  speed: number;
}

/**
 * Progress callback type
 */
export type ProgressCallback = (progress: DownloadProgress) => void;

export declare const DB_NAME: string;
export declare const DB_VERSION: number;
export declare const STORE_NAME: string;

export declare function getDistributionConfig(): import("../config/schema/runtime/distribution.schema.js").DistributionConfigSchema;
export declare function getDefaultConcurrency(): number;
export declare function getMaxRetries(): number;
export declare function getInitialRetryDelayMs(): number;
export declare function getMaxRetryDelayMs(): number;
export declare function getCdnBasePath(): string | null;
export declare function getProgressUpdateIntervalMs(): number;
export declare function getRequiredContentEncoding(): string | null;
