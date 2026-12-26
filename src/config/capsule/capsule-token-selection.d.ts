import type { TargetPlan } from "../target-plan.js";

export interface CapsuleTokenSelection {
  schema: 'doppler.capsule-token-selection/v1';
  generationContract: 'doppler.generation-contract/v1';
  logitsDtype: 'f32';
  kernelModules: string[];
}
export declare function validateCapsuleTokenSelection(plan: TargetPlan, modules?: {
  id: string; file: string; digest: string; sourceHash: string;
}[]): CapsuleTokenSelection;
