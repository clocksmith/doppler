export type ExecutionScheduleKind = 'linear' | 'fixed-loop';
export type ExecutionAnchorAction = 'none' | 'save-prelude' | 'restore-prelude';

export interface ExecutionScheduleStepInput {
  stepId?: number;
  passId?: number | null;
  weightLayerId: number;
  stateSlotId: number;
  layerType?: string;
  anchorAction?: ExecutionAnchorAction;
  readsPriorPass?: boolean;
}

export interface ExecutionScheduleExpectedSlotCounts {
  sliding?: number | null;
  full?: number | null;
}

export interface ExecutionScheduleSchema {
  kind: ExecutionScheduleKind;
  weightLayers?: number;
  executionLayers?: number;
  coreStart?: number;
  coreEnd?: number;
  passes?: number;
  blockSize?: number;
  gateRank?: number;
  steps?: readonly ExecutionScheduleStepInput[];
  expectedSlotCounts?: ExecutionScheduleExpectedSlotCounts | null;
}

export interface CompiledExecutionScheduleStep {
  readonly stepId: number;
  readonly passId: number | null;
  readonly weightLayerId: number;
  readonly stateSlotId: number;
  readonly layerType: string;
  readonly isBlockBoundary: boolean;
  readonly anchorAction: ExecutionAnchorAction;
  readonly readsPriorPass: boolean;
  readonly loopLayerIndex: number | null;
}

export interface CompiledExecutionSlotSpec {
  readonly stateSlotId: number;
  readonly weightLayerId: number;
  readonly passId: number | null;
  readonly layerType: string;
  readonly kvLayout: 'ring' | 'contiguous';
}

export interface CompiledExecutionSchedule {
  readonly kind: ExecutionScheduleKind;
  readonly weightLayers: number;
  readonly executionLayers: number;
  readonly stateSlotCount: number;
  readonly coreStart: number | null;
  readonly coreEnd: number | null;
  readonly coreWidth: number;
  readonly passes: number;
  readonly blockSize: number | null;
  readonly gateRank: number | null;
  readonly steps: readonly CompiledExecutionScheduleStep[];
  readonly slots: readonly CompiledExecutionSlotSpec[];
  readonly slotLayerTypes: readonly string[];
  readonly slidingSlotCount: number;
  readonly fullSlotCount: number;
  readonly expectedSlotCounts: {
    readonly sliding: number | null;
    readonly full: number | null;
  } | null;
}

export interface CompileExecutionScheduleOptions {
  numLayers: number;
  layerTypes?: readonly string[] | null;
  slidingWindow?: number | null;
  session?: {
    usePostFfnNextInputRMSNormPairFusion?: boolean;
    useSandwichRMSNormPairFusion?: boolean;
  } | null;
}

export interface ExpectedScheduleSlotGeometry {
  stateSlotCount?: number | null;
  slidingSlots?: number | null;
  fullSlots?: number | null;
  requireSlidingRing?: boolean;
}

export declare const EXECUTION_SCHEDULE_KINDS: readonly ['linear', 'fixed-loop'];
export declare const EXECUTION_ANCHOR_ACTIONS: readonly ['none', 'save-prelude', 'restore-prelude'];

export declare function normalizeScheduleLayerType(layerType: unknown): string | null;

export declare function buildLinearScheduleSteps(
  numLayers: number,
  layerTypes?: readonly string[] | null
): readonly CompiledExecutionScheduleStep[];

export declare function deriveFixedLoopScheduleSteps(
  config: {
    weightLayers: number;
    coreStart: number;
    coreEnd: number;
    passes: number;
    blockSize: number;
  },
  layerTypes?: readonly string[] | null
): readonly CompiledExecutionScheduleStep[];

export declare function assertExecutionScheduleSessionCompatibility(
  compiledSchedule: CompiledExecutionSchedule | null | undefined,
  session?: {
    usePostFfnNextInputRMSNormPairFusion?: boolean;
    useSandwichRMSNormPairFusion?: boolean;
  } | null
): void;

export declare function assertScheduleSlotGeometry(
  compiledSchedule: CompiledExecutionSchedule,
  expected?: ExpectedScheduleSlotGeometry | null
): void;

export declare function validateExecutionV1Schedule(
  schedule: ExecutionScheduleSchema | null | undefined
): ExecutionScheduleSchema | null;

export declare function compileExecutionSchedule(
  rawSchedule: ExecutionScheduleSchema | null | undefined,
  options: CompileExecutionScheduleOptions
): CompiledExecutionSchedule;
