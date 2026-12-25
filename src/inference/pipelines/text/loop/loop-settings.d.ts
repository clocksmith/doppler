/** Numbers a fixed-loop model was trained with. None has a safe default, so the manifest must state each one. */
export interface LoopSettings {
  rmsNormEps: number;
  slidingWindow: number;
  gateRank: number;
  sconvKernelSize: number;
  dRel: number;
  relExtent: number;
  qkL2ClipThreshold: number;
  relL2ClipThreshold: number;
  logScalingAlpha: number;
  logScalingNFloor: number;
  mlpGateSoftcap: number;
  mlpUpSoftcap: number;
  routeScale: number;
}

/** Throws, naming the field, when a setting is missing or is not a positive number. */
export declare function resolveLoopSettings(config: {
  rmsNormEps?: number | null;
  slidingWindow?: number | null;
  executionSchedule?: { gateRank?: number | null } | null;
  loopArchitecture?: Record<string, unknown> | null;
}): LoopSettings;
