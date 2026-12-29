import type { RDRRManifest } from '../formats/rdrr/types.js';
import type { SourceRuntimeShardSource } from '../formats/source-runtime.js';
import type { SourceStorageContext } from './source-storage-context.js';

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
}

export interface ArtifactStorageContext extends SourceStorageContext {
  preflight?: () => Promise<void>;
  loadAuxiliaryFile: ((path: string) => Promise<ArrayBuffer | null>) | null;
  /** Start fetching and checking the first shard a text load needs; a failure surfaces on its first read. */
  startReadAhead?: () => void;
  /** Free verified shard bytes kept by retainedVerifiedBytes; later ranges read from the source again. */
  releaseRetainedSources?: () => void;
  /** True when the bytes behind this context were already verified (for example a verified OPFS download). */
  hashesTrusted?: boolean;
}

export interface CreateNodeFileArtifactStorageContextOptions {
  /** Defaults to true. Pass false explicitly to skip shard digest verification. */
  verifyHashes?: boolean;
  verificationBufferBytes?: number;
  /** Keep whole verified shards in memory, up to this many bytes, and serve ranges from them. */
  retainedVerifiedBytes?: number;
}

export interface CreateHttpArtifactStorageContextOptions {
  /** Defaults to true. Pass false explicitly to skip shard digest verification. */
  verifyHashes?: boolean;
  verificationBufferBytes?: number;
  /** Keep whole verified shards in memory, up to this many bytes, and serve ranges from them. */
  retainedVerifiedBytes?: number;
  rangeCacheBlockBytes?: number;
  rangeCacheMaxBytes?: number;
  rangeCacheMinBytes?: number;
}

export interface CreateOpfsArtifactStorageContextOptions {
  opfsRootDir: string;
  useSyncAccessHandle: boolean;
  maxConcurrentHandles: number;
  verifyHashes?: boolean;
  hashesTrusted?: boolean;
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
