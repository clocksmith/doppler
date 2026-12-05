import type { MixedGeometryKVCache } from './mixed-geometry.js';

export interface MixedKVRowJournal {
  startPos: number;
  numTokens: number;
  ranges: Array<{ slotId: number; byteOffset: number; bytes: number; journalOffset: number }>;
  /** Journal bytes copied: keys and values of every saved row. */
  bytes: number;
  currentSeqLen: number;
  totalTokensSeen: number;
  slotSeqLens: number[];
}

/**
 * Records into `encoder` copies of the rows that writes to positions
 * [startPos, startPos + numTokens) can overwrite, and opens the cache's write guard.
 */
export declare function captureRowJournal(
  cache: MixedGeometryKVCache,
  encoder: GPUCommandEncoder,
  startPos: number,
  numTokens: number
): MixedKVRowJournal;
/** Records copies that put every journaled row back. The caller submits and waits. */
export declare function recordRowJournalRestore(
  cache: MixedGeometryKVCache,
  encoder: GPUCommandEncoder,
  journal: MixedKVRowJournal
): void;
export declare function restoreRowJournalMetadata(cache: MixedGeometryKVCache, journal: MixedKVRowJournal): void;
/** Closes the guard; frees the journal buffer if it grew past `retainBytes` (default 64 MiB). */
export declare function endRowJournal(cache: MixedGeometryKVCache, retainBytes?: number): void;
export declare function getRowJournalBufferBytes(cache: MixedGeometryKVCache): number;
