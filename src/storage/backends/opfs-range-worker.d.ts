/** First message: the directory every later path is relative to. */
export interface OpfsRangeWorkerRoot { root: FileSystemDirectoryHandle }
export interface OpfsRangeWorkerRead { id: number; path: string; start: number; length: number | null }
/** Opens these files and keeps them open until a release. */
export interface OpfsRangeWorkerHold { id: number; hold: string[] }
/** Closes every file handle, then replies. `exit` also ends the worker. */
export interface OpfsRangeWorkerRelease { id: number; release: 'handles' | 'exit' }
export type OpfsRangeWorkerRequest = OpfsRangeWorkerRoot | OpfsRangeWorkerRead | OpfsRangeWorkerHold | OpfsRangeWorkerRelease;
export interface OpfsRangeWorkerReply { id: number; bytes?: ArrayBuffer; error?: { name: string; message: string } }
