import type {
  CompiledExecutionSchedule,
  CompiledExecutionScheduleStep,
} from '../../../../config/schema/execution/execution-schedule.schema.js';

export declare function resolvePipelineExecutionSchedule(config: {
  numLayers: number;
  layerTypes?: readonly string[] | null;
  slidingWindow?: number | null;
  executionSchedule?: CompiledExecutionSchedule | null;
}): CompiledExecutionSchedule;

export declare function executeFixedLoopSchedule(
  initialHiddenBuffer: GPUBuffer,
  numTokens: number,
  startPos: number,
  context: Record<string, unknown>,
  options?: {
    signal?: AbortSignal | null;
    onStepComplete?: (step: CompiledExecutionScheduleStep, hiddenBuffer: GPUBuffer) => Promise<void> | void;
  }
): Promise<GPUBuffer>;

export declare function walkExecutionSchedule<T = unknown>(
  schedule: CompiledExecutionSchedule,
  options: {
    onLinearStep: (step: CompiledExecutionScheduleStep) => Promise<T>;
    runFixedLoop: (schedule: CompiledExecutionSchedule) => Promise<T>;
  }
): Promise<T>;
