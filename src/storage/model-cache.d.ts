export interface EnsureModelCachedResult {
  cached: boolean;
  fromCache: boolean;
  cacheState: 'hit' | 'verified-hit' | 'manifest-refresh' | 'imported' | 'error';
  modelId: string;
  error: string | null;
}

export interface CacheProgressEvent {
  stage: 'cache-hit' | 'cache-refresh' | 'cache-invalidate' | 'download-start' | 'downloading' | 'download-complete';
  modelId?: string;
  message?: string;
  percent?: number;
  totalBytes?: number;
  downloadedBytes?: number;
  totalShards?: number;
  completedShards?: number;
  speed?: number;
  speedFormatted?: string;
  totalFormatted?: string;
  downloadedFormatted?: string;
  eta?: string;
}

export interface CachedModelSourceResult extends EnsureModelCachedResult {
  manifest: Record<string, unknown>;
  manifestText: string;
  manifestHash: string;
  storageContext: Record<string, unknown>;
  storageBackend: 'opfs';
  totalBytes: number;
}

export interface EnsureModelCachedSourceOptions {
  /** Separate metadata URL. Requires expectedManifestHash; artifact URLs keep using baseUrl. */
  manifestUrl?: string;
  expectedManifestHash?: string | { hex?: string; hash?: string; digest?: string };
  signal?: AbortSignal;
  /** Non-persistent opt-in to bypass advisory navigator.storage.estimate() caps. */
  allowAdvisoryQuotaBypass?: boolean;
  /** Explicit ceiling in bytes enforced whenever allowAdvisoryQuotaBypass is true. */
  maxAuthorizedBytes?: number;
  /** Best-effort navigator.storage.persist() call before starting network shard downloads. */
  requestPersistence?: boolean;
}

export declare function ensureModelCached(
  modelId: string,
  modelBaseUrl: string,
  onProgress?: ((progress: CacheProgressEvent) => void) | null
): Promise<EnsureModelCachedResult>;

export declare function ensureModelCachedSource(
  modelId: string,
  modelBaseUrl: string,
  onProgress?: ((progress: CacheProgressEvent) => void) | null,
  options?: EnsureModelCachedSourceOptions
): Promise<CachedModelSourceResult>;

export declare function loadPersistentModelSource(
  modelId: string,
  onProgress?: ((progress: CacheProgressEvent) => void) | null,
  signal?: AbortSignal,
  options?: {
    /** Check each shard's digest when it is first read instead of all of them before returning. */
    verifyOnRead?: boolean;
    retainedVerifiedBytes?: number;
    retainedReadAhead?: boolean;
  }
): Promise<CachedModelSourceResult | null>;
