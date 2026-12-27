export declare const _commitPrefillHiddenChunk: any;
/** The generator members the token-chunked prefill loop uses. */
export interface TokenChunkPrefillHost {
  _state: { prefillSchedulingPolicy?: { id?: string; yieldBetweenChunks?: string } | null };
  _resolvePrefillTokenChunkSize(ids: number[], options?: Record<string, unknown>): number | null;
  _prefillToHidden(ids: number[], options: Record<string, unknown>): Promise<unknown>;
  _commitPrefillHiddenChunk(value: unknown): Promise<void>;
}
/** Token-chunked prefill under the session's chunk policy; resolves to the last chunk's _prefillToHidden result. */
export declare function _prefillInputIdsToHidden(this: TokenChunkPrefillHost, inputIds: number[], opts: Record<string, unknown>): Promise<unknown>;
export declare const _prefillInputIdsToLogits: any;
export declare const _prefillPromptToLogits: any;
export declare const _prefillToHidden: any;
export declare const _prefill: any;
