import type { CreateArtifactStorageContextOptions, ArtifactStorageContext } from './artifact-storage-context.js';
export function createArtifactRangeLoaders(options: {
  shardSources: Array<{ path: string; size: number }>;
  readRange: CreateArtifactStorageContextOptions['readRange'];
  readInto: CreateArtifactStorageContextOptions['readInto'] | null;
  ensureVerifiedSource: (path: string) => Promise<void>;
  readRetainedRange: (index: number, start: number, length: number) => Promise<ArrayBuffer | null>;
}): Pick<ArtifactStorageContext, 'loadShardRange' | 'loadShardRangeInto'>;
export function listReadAheadShards(
  tensors: Record<string, { role?: string; shard?: number; spans?: Array<{ shardIndex: number }> }> | null | undefined
): number[] | null;
export interface RetainedShardSource { path: string; size: number }
export function createRetainedSources<T extends RetainedShardSource>(options: {
  shardSources: T[];
  readVerifiedSource: (descriptor: T) => Promise<ArrayBuffer>;
  /** Shared with the whole-source verifier: one entry per shard that is verified or being verified. */
  verifiedSourceTasks: Map<string, Promise<void>>;
  /** Zero keeps nothing. */
  maxBytes: number;
  /** Ascending shard indices worth fetching early; null means every shard. */
  readAhead?: number[] | null;
}): {
  startReadAhead: () => void;
  readRetainedRange: (index: number, start: number, length: number) => Promise<ArrayBuffer | null>;
  releaseRetainedSources: () => void;
};
export function listUnreadableShards(
  shardSources: RetainedShardSource[],
  readRange: CreateArtifactStorageContextOptions['readRange']
): Promise<string[]>;
