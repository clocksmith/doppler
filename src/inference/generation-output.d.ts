import type { ReasoningOutputContract } from '../config/reasoning-output.js';
import type { IncrementalTokenDecoder } from './tokenizers/bundled/incremental-decoder.js';
export type GenerationPhase = 'preparing' | 'thinking' | 'writing';
export declare const GENERATION_PHASES: readonly GenerationPhase[];
export interface OutputTokenizer {
  decode(ids: number[], skipSpecialTokens?: boolean, trim?: boolean): string;
  createIncrementalDecoder(): IncrementalTokenDecoder;
  createRawIncrementalDecoder?(): IncrementalTokenDecoder;
}
export interface GenerationOutputDecoderOptions {
  promptTokenIds?: readonly number[] | null;
  onPhase?: ((phase: GenerationPhase) => void) | null;
  inkling2Chat?: boolean;
}
export function createGenerationOutputDecoder(tokenizer: OutputTokenizer,
  contract: ReasoningOutputContract | null | undefined, stopTokenIds?: readonly number[],
  options?: GenerationOutputDecoderOptions): IncrementalTokenDecoder;
export function validateGenerationOutputTokenizer(tokenizer: OutputTokenizer,
  contract: ReasoningOutputContract | null | undefined, stopTokenIds?: readonly number[]): ReasoningOutputContract | null | undefined;
export function decodeGenerationOutput(tokenizer: OutputTokenizer,
  contract: ReasoningOutputContract | null | undefined, stopTokenIds: readonly number[],
  tokenIds: number[], complete?: boolean, stopReason?: string | null,
  options?: GenerationOutputDecoderOptions): string;
export function decodeGenerationStream(tokens: AsyncIterable<number>, decoder: IncrementalTokenDecoder,
  options?: { signal?: AbortSignal; onToken?: (id: number, text: string) => void;
    onPhase?: ((phase: GenerationPhase) => void) | null;
    getStopReason?: () => string | null | undefined }): AsyncGenerator<string>;

export interface ReasoningDecoderControl {
  state: string;
  rawCharacters: number;
  rawTokens: number;
  finalCharacters: number;
  closed: boolean;
  hasFinalContent: boolean;
  lastPhase?: GenerationPhase | null;
}
