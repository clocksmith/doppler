import type { CreateArtifactStorageContextOptions, StorageHttpTelemetryHooks } from './artifact-storage-context.js';

export declare const WORKER_POOL_UNAVAILABLE_CODE: 'HTTP_VERIFIED_SHARD_WORKER_UNAVAILABLE';
export declare const WORKER_POOL_CANCELED_CODE: 'HTTP_VERIFIED_SHARD_WORKER_CANCELED';

export interface HttpVerifiedShardWorkerTaskOptions {
  readonly url: string;
  readonly path: string;
  readonly offset?: number;
  readonly length: number;
  readonly expectedHash: string;
  readonly origin?: 'prefetch' | 'demand';
}

export interface HttpVerifiedShardWorkerPoolStats {
  readonly maxWorkers: number;
  readonly activeWorkers: number;
  readonly busyWorkers: number;
  readonly queuedTasks: number;
  readonly totalSpawned: number;
  readonly totalTerminated: number;
  readonly unavailable: boolean;
  readonly releasing: boolean;
  readonly closed: boolean;
}

export interface HttpVerifiedShardWorkerPool {
  isAvailable: () => boolean;
  fetchAndVerify: (options: HttpVerifiedShardWorkerTaskOptions) => Promise<ArrayBuffer>;
  markDemanded: (path: string) => void;
  drainForRelease: () => string[];
  close: () => void;
  getStats: () => HttpVerifiedShardWorkerPoolStats;
}

export interface CreateHttpVerifiedShardWorkerPoolOptions {
  readonly maxWorkers?: number;
  readonly httpHooks?: StorageHttpTelemetryHooks | null;
  readonly spawn?: () => Worker;
}

export interface HttpVerifiedShardWorkerBridge {
  readonly readVerifiedSourceWorker: CreateArtifactStorageContextOptions['readVerifiedSourceWorker'];
  readonly onMarkDemanded: CreateArtifactStorageContextOptions['onMarkDemanded'];
  readonly onReleaseRetained: CreateArtifactStorageContextOptions['onReleaseRetained'];
  readonly close: CreateArtifactStorageContextOptions['close'];
}

export declare function resolveHttpShardUrl(root: string, filename: string): string;
export declare function resolveHttpVerifiedShardWorkerCount(override?: number): number;
export declare function isHttpVerifiedShardWorkerPoolSupported(): boolean;
export declare function createHttpVerifiedShardWorkerPool(
  options?: CreateHttpVerifiedShardWorkerPoolOptions
): HttpVerifiedShardWorkerPool;
export declare function createHttpVerifiedShardWorkerBridge(options: {
  root: string;
  enabled: boolean;
  httpHooks?: StorageHttpTelemetryHooks | null;
  maxWorkers?: number;
  spawn?: () => Worker;
}): HttpVerifiedShardWorkerBridge;
