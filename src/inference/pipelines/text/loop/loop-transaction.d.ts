import type { PipelineState } from '../state.js';

export interface LoopTransactionOptions {
  signal?: AbortSignal;
  _simulateLoopRollbackFailure?: boolean;
  _loopRollbackMode?: LoopRollbackMode;
  [key: string]: unknown;
}

export declare function isFixedLoopPipelineState(state: Partial<PipelineState> | null | undefined): boolean;
export declare function assertLoopSessionUsable(state: Partial<PipelineState>): void;
export type LoopRollbackMode = 'full' | 'delta';
/**
 * `_loopRollbackMode` in opts, then runtime.inference.session.decodeLoop.rollback, then Node's
 * DOPPLER_LOOP_ROLLBACK=full; otherwise 'delta'.
 */
export declare function resolveLoopRollbackMode(
  state: Partial<PipelineState> | null | undefined,
  opts: LoopTransactionOptions | null | undefined
): LoopRollbackMode;
/**
 * Runs one sequence mutation on a fixed-loop session; on failure or abort restores the KV rings,
 * conv history and sequence counters to their state before the call. 'full' copies every ring and
 * waits; 'delta' copies only the rows positions [currentSeqLen, currentSeqLen + plan.tokens) can
 * overwrite, without waiting, and refuses writes outside them.
 */
export declare function withLoopSequenceTransaction<T>(
  state: PipelineState,
  opts: LoopTransactionOptions | null | undefined,
  action: (scopedOpts: LoopTransactionOptions) => Promise<T>,
  plan?: { tokens: number }
): Promise<T>;
/**
 * Runs one decode step with the fixed-loop session's bind-group cache active on the device,
 * when decodeLoop.bindGroupReuse is true, or when omitted and Node's
 * DOPPLER_LOOP_BIND_GROUP_REUSE is 1 or true. Other pipelines run unchanged.
 */
export declare function withLoopDecodeBindGroupReuse<T>(
  state: PipelineState,
  action: () => Promise<T>
): Promise<T>;
