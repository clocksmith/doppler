export interface SourceAssetDownloadOptions {
  store?: import('../shard-manager.js').ModelStoreSession;
  signal?: AbortSignal | null;
  onProgress?: (receivedBytes: number) => void;
}

export interface SourceAssetDescriptor {
  path: string;
  size?: number | null;
  hash?: string | null;
  hashAlgorithm?: string | null;
}

export interface SourceAssetDownloadResult {
  source: 'http';
  path: string;
  bytes: number;
}

export declare function joinArtifactUrl(baseUrl: string, relativePath: string): string;
export declare function downloadSourceAsset(
  url: string | URL,
  asset: SourceAssetDescriptor,
  options?: SourceAssetDownloadOptions
): Promise<SourceAssetDownloadResult>;
export declare function downloadShard(
  baseUrl: string,
  shardIndex: number,
  shardInfo: import('../distribution-transport.js').DistributionShardInfo,
  options?: import('../distribution-transport.js').DownloadShardOptions
): Promise<import('../distribution-transport.js').DownloadShardResult>;
