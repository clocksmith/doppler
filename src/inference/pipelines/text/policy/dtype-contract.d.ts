export interface ResolvedActivationDtype {
  activationDtype: 'f16' | 'f32' | null;
  source: 'executionPlan' | 'runtimeConfig' | 'modelConfig' | 'none';
  allSources: {
    executionPlan: 'f16' | 'f32' | null;
    runtimeConfig: 'f16' | 'f32' | null;
    modelConfig: 'f16' | 'f32' | null;
  };
}

export interface DtypeConsistencyResult {
  consistent: boolean;
  values: {
    executionPlan: 'f16' | 'f32' | null;
    runtimeConfig: 'f16' | 'f32' | null;
    layerContext: 'f16' | 'f32' | null;
  };
}

export type { ImplicitDtypeTransitionOptions } from "../../../../config/dtype-transition-contract.js";

/**
 * Assert dtype consistency across all resolution paths.
 * Logs a warning if they disagree. Does not throw.
 */
export declare function assertDtypeConsistency(
  executionPlanState: Record<string, unknown> | null,
  runtimeConfig: Record<string, unknown> | null,
  layerContext: Record<string, unknown> | null
): DtypeConsistencyResult;

export { assertImplicitDtypeTransitionAllowed } from "../../../../config/dtype-transition-contract.js";
