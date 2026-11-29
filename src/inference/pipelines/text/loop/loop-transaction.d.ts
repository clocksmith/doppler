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
