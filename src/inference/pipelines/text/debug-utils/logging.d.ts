/**
 * Logging functions for pipeline debug tracing.
 *
 * Provides category-specific logging for each pipeline stage:
 * embedding, layers, attention, FFN, KV cache, logits, sampling, I/O, and performance.
 *
 * Log format: [CATEGORY] message
 * This enables post-filtering: grep -E "^\[LAYER\]|\[ATTN\]"
 *
 * @module inference/pipelines/text/debug-utils/logging
 */

// ============================================================================
// Logging Functions
// ============================================================================

/**
 * Log layer entry/exit.
 */
export function logLayer(
  layerIdx: number,
  phase: 'enter' | 'exit',
  isPrefill: boolean,
  info: { numTokens?: number; maxAbs?: number; sample?: number[] }
): void;

/**
 * Log attention details.
 */
export function logAttn(
  layerIdx: number,
  isPrefill: boolean,
  info: {
    numTokens: number;
    kvLen: number;
    startPos?: number;
    maxAbsQ?: number;
    maxAbsK?: number;
    maxAbsV?: number;
    maxAbsOut?: number;
  }
): void;

/**
 * Log FFN details.
 */
export function logFFN(
  layerIdx: number,
  info: { maxAbsGate?: number; maxAbsUp?: number; maxAbsOut?: number }
): void;
