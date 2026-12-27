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
  /** Receives text from thinking blocks as it becomes stable; without it thinking is not decoded. */
  onThinking?: ((text: string) => void) | null;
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
    getStopReason?: () => string | null | undefined;
    /** Called once, after the last text, with the reason the answer ended. */
    onStopReason?: ((reason: string) => void) | null }): AsyncGenerator<string>;

export interface DecodedTokenIdsPipeline {
  tokenizer?: OutputTokenizer & {
    backend?: { createIncrementalDecoder?: () => IncrementalTokenDecoder };
    getSpecialTokens?: () => { eos?: number };
  };
  modelConfig?: {
    stopTokenIds?: readonly number[];
    reasoningOutput?: ReasoningOutputContract | null;
    chatTemplateType?: string | null;
  };
  getStats?: () => { stopReason?: string | null } | null;
  generateTokenIds(prompt: unknown, options?: Record<string, unknown>): Promise<{
    inputTokenIds?: ArrayLike<number> | null;
    tokenIds?: ArrayLike<number> | null;
    stats?: { stopReason?: string | null } | null;
  } | null | undefined>;
}

export function generateDecodedTokenIds(
  pipeline: DecodedTokenIdsPipeline,
  prompt: unknown,
  executionOptions: Record<string, unknown> & {
    onToken?: ((id: number, text: string) => void) | null;
    onPhase?: ((phase: GenerationPhase) => void) | null;
    onThinking?: ((text: string) => void) | null;
    useChatTemplate?: boolean;
    inputIds?: unknown;
  }
): Promise<{
  inputTokenIds: number[] | null;
  tokenIds: number[];
  stats: Record<string, unknown> | null;
  outputText: string;
  /** Present when `onThinking` was given: all thinking text, in order. */
  thinkingText?: string;
}>;

export interface ReasoningDecoderControl {
  state: string;
  rawCharacters: number;
  rawTokens: number;
  finalCharacters: number;
  closed: boolean;
  hasFinalContent: boolean;
  lastPhase?: GenerationPhase | null;
}
