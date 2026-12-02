import type { PipelineState } from '../state.js';

export interface LoopTransactionOptions {
  signal?: AbortSignal;
  _simulateLoopRollbackFailure?: boolean;
  [key: string]: unknown;
}

export declare function isFixedLoopPipelineState(state: Partial<PipelineState> | null | undefined): boolean;
export declare function assertLoopSessionUsable(state: Partial<PipelineState>): void;
export declare function withLoopSequenceTransaction<T>(
  state: PipelineState,
  opts: LoopTransactionOptions | null | undefined,
  action: (scopedOpts: LoopTransactionOptions) => Promise<T>
): Promise<T>;
/**
 * Runs one decode step with the fixed-loop session's bind-group cache active on the device,
 * when `DOPPLER_LOOP_BIND_GROUP_REUSE` is `1` or `true`. Otherwise, for other pipelines, and where
 * there is no process environment, the action runs unchanged.
 */
export declare function withLoopDecodeBindGroupReuse<T>(
  state: PipelineState,
  action: () => Promise<T>
): Promise<T>;
