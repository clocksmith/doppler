export interface IncrementalTokenDecoder {
  push(tokenId: number): string;
  pendingText(): string;
  finish(options?: { stopReason?: string | null }): string;
  configurePrompt?(promptTokenIds: readonly number[] | null | undefined): void;
  getUsage?(): { rawCharacters: number; rawTokens: number; finalCharacters: number; state: string };
  snapshot?(): unknown;
  clone?(): IncrementalTokenDecoder;
}
export function createBundledIncrementalDecoder(options: {
  tokenForId(id: number): string | undefined;
  byteLevel: boolean;
  byteDecoder: Map<string, number>;
  wordPiece: boolean;
  splitEveryCharacter: boolean;
  wordPiecePrefix: string;
}): IncrementalTokenDecoder;
