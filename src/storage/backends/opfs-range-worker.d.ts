/** First message: the directory every later path is relative to. */
export interface OpfsRangeWorkerRoot { root: FileSystemDirectoryHandle }
/** With `digest`, the worker hashes the range and replies with the hash in place of the bytes. */
export interface OpfsRangeWorkerRead { id: number; path: string; start: number; length: number | null; digest?: 'SHA-256' }
/** Opens these files and keeps them open until a release. */
export interface OpfsRangeWorkerHold { id: number; hold: string[] }
/** Closes every file handle, then replies. `exit` also ends the worker. */
export interface OpfsRangeWorkerRelease { id: number; release: 'handles' | 'exit' }
/** A request before the reader numbers it. */
export type OpfsRangeReaderMessage = Omit<OpfsRangeWorkerRead, 'id'> | Omit<OpfsRangeWorkerHold, 'id'> | Omit<OpfsRangeWorkerRelease, 'id'>;
export type OpfsRangeWorkerRequest = OpfsRangeWorkerRoot | OpfsRangeWorkerRead | OpfsRangeWorkerHold | OpfsRangeWorkerRelease;
export interface OpfsRangeWorkerReply { id: number; bytes?: ArrayBuffer; digest?: string; error?: { name: string; message: string } }
/** The part of a synchronous access handle the worker uses. TypeScript describes it only in its worker library. */
export interface OpfsReadHandle {
  mode?: string;
  getSize(): number;
  read(buffer: Uint8Array, options: { at: number }): number;
  close(): void;
}
export interface OpfsReadableFile { createSyncAccessHandle(options: { mode: 'read-only' }): Promise<OpfsReadHandle> }
