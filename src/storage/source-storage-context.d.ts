import type { RuntimeModelContract } from '../inference/runtime-model.js';
import type { SourceRuntimeShardSource } from '../formats/source-runtime.js';

export interface CreateSourceStorageContextOptions {
  model?: RuntimeModelContract | null;
  manifest?: RuntimeModelContract | null;
  shardSources?: SourceRuntimeShardSource[] | null;
  readRange: (
    path: string,
    offset: number,
    length: number
  ) => Promise<ArrayBuffer | Uint8Array>;
  /** Fills caller-owned storage without retaining or mutating it after resolution. */
  readInto?: (path: string, offset: number, destination: Uint8Array) => Promise<number>;
  streamRange?: (
    path: string,
    offset: number,
    length: number,
    options?: { chunkBytes?: number }
  ) => AsyncIterable<ArrayBuffer | Uint8Array>;
  readText?: (path: string) => Promise<string | Record<string, unknown> | null | undefined>;
  readBinary?: (path: string) => Promise<ArrayBuffer | Uint8Array>;
  close?: (() => Promise<void>) | null;
  tokenizerJsonPath?: string | null;
  tokenizerConfigPath?: string | null;
  tokenizerModelPath?: string | null;
  verifyHashes?: boolean;
  sourceHashesTrusted?: boolean;
}

export interface SourceStorageContext {
  rangeLease?: import('./verified-piece-gather.js').VerifiedRangeLeasePort;
  preflight?: () => Promise<void>;
  loadShard: (index: number) => Promise<ArrayBuffer | Uint8Array>;
  loadShardRange: ((
    index: number,
    offset?: number,
    length?: number | null
  ) => Promise<ArrayBuffer | Uint8Array>) | null;
  loadShardRangeInto: ((index: number, offset: number, destination: Uint8Array) => Promise<number>) | null;
  /** Streams verified shard ranges. Retained RDRR hits yield isolated caller-owned
   * copies by default; pass borrowRetainedView: true only from audited read-only
   * consumers that will not mutate or transfer/detach chunk.buffer. Custom non-retained
   * streamRange fallbacks forward the underlying reader's chunks. */
  streamShardRange: ((
    index: number,
    offset?: number,
    length?: number | null,
    options?: { chunkBytes?: number; borrowRetainedView?: boolean }
  ) => AsyncIterable<Uint8Array>) | null;
  loadTokenizerJson: (() => Promise<Record<string, unknown> | null>) | null;
  loadTokenizerModel: ((pathHint?: string) => Promise<ArrayBuffer | null>) | null;
  loadAuxiliaryFile: ((path: string) => Promise<ArrayBuffer | null>) | null;
  loadTensorsJson?: (() => Promise<string | Record<string, unknown> | null>) | null;
  verifyHashes: boolean;
  close?: (() => Promise<void>) | null;
}

export declare function createSourceStorageContext(
  options: CreateSourceStorageContextOptions
): SourceStorageContext;
