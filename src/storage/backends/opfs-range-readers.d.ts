import type { OpfsRangeWorkerHold, OpfsRangeWorkerRead, OpfsRangeWorkerRelease } from './opfs-range-worker.js';

/** A request before the reader numbers it. */
export type OpfsRangeReaderMessage = Omit<OpfsRangeWorkerRead, 'id'> | Omit<OpfsRangeWorkerHold, 'id'> | Omit<OpfsRangeWorkerRelease, 'id'>;

export interface OpfsRangeReaders {
  /** Opens these files and keeps them open, so nothing can write them until `release` or `close`. */
  hold(paths: Iterable<string>): Promise<void>;
  /** Rejects with NotSupportedError when this browser cannot read stored files from a worker. */
  read(path: string, start: number, length: number | null): Promise<ArrayBuffer>;
  /** The file's SHA-256 in hex, read and hashed in the worker that owns the file. Holds the whole file in memory meanwhile. */
  sha256(path: string): Promise<string>;
  /** Closes the workers' file handles, so the files can be written or removed. Later reads reopen them. */
  release(): Promise<void>;
  /** Finishes accepted reads, then ends the workers. */
  close(): Promise<void>;
}
export declare function createOpfsRangeReaders(
  root: FileSystemDirectoryHandle, options?: { spawn?: () => Worker }
): OpfsRangeReaders;
