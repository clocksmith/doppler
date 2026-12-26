import type { DopplerErrorCode } from '../../../errors/doppler-error.js';

export interface DistributedPlanCompatibility {
  artifactIdentityHash?: string | null;
  manifestHash?: string | null;
  executionGraphDigest?: string | null;
  integrityExtensionsHash?: string | null;
}

export interface DistributedPlanValidationOptions {
  expectedCompatibility?: DistributedPlanCompatibility | null;
  expectedPlanId?: string | null;
  expectedTopologyHash?: string | null;
}

export interface DistributedPlanValidationResult {
  valid: boolean;
  errors: string[];
  code: DopplerErrorCode | null;
}

export declare function validateDistributedPlan(
  plan: Record<string, unknown>,
  options?: DistributedPlanValidationOptions
): DistributedPlanValidationResult;

export declare function parseDistributedPlan(
  jsonString: string,
  options?: DistributedPlanValidationOptions
): Record<string, unknown>;
