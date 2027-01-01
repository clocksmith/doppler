export type GateUpPathMode = 'fused' | 'split' | 'implicit';

export type GateUpPathReason =
  | 'missing-context'
  | 'explicit-fused-variant'
  | 'explicit-step-precision'
  | 'non-q4k-prefill-steps'
  | 'variant-separate-gate-up'
  | 'multirow-tiled-prefill-variant'
  | 'implicit-rule-selection';

export declare const canFuseSplitPrefillF16GateUpPath: any;
export declare const constantsEqual: any;
export declare const hasExplicitMatmulPrecision: any;
export declare const hasQ4KMaterialization: any;
export declare const isQ4KMatmulVariant: any;
export declare const normalizeFusedGateUpPipelineConstants: any;
export declare const resolveDenseFFNFusedPathDtypes: any;
export declare const resolveDenseFFNMatmulStepDtype: any;
export declare const resolveFusedGateUpPipelineConstants: any;
export declare const resolveFusedGateUpVariant: any;
export declare const resolveFusedGateUpWeights: any;
export declare const resolveGateUpPathMode: any;

export declare function resolveGateUpPathDecision(options?: {
  kernelPath?: Record<string, unknown> | null;
  phase?: 'prefill' | 'decode' | null;
  layerIdx?: number;
  numTokens?: number;
}): {
  mode: GateUpPathMode;
  reason: GateUpPathReason;
};

export declare function resolveDenseGateUpExecutionDecision(options?: {
  kernelPath?: Record<string, unknown> | null;
  phase?: 'prefill' | 'decode' | null;
  layerIdx?: number;
  numTokens?: number;
  hasGate?: boolean;
  hasUp?: boolean;
  hasDown?: boolean;
  hasFusedWeights?: boolean;
  inputIsSupported?: boolean;
  hasLoRA?: boolean;
  gateDtype?: string | null;
  upDtype?: string | null;
  dtypeMatches?: boolean;
  dtypeSupported?: boolean;
  hasQ4KMaterialization?: boolean;
  activationDtype?: string | null;
  f16BatchSupported?: boolean;
  useLargeBatchF16F32FusedGateUp?: boolean;
  hiddenSizeAligned32?: boolean;
  useDoubleWideMlp?: boolean;
  requiresRotationActivation?: boolean;
}): {
  gateUpPathMode: GateUpPathMode;
  gateUpPathReason: GateUpPathReason;
  splitPrefillF16FusionAllowed: boolean;
  useFusedGateUpByRule: boolean;
  useFusedGateUp: boolean;
};

export function shouldMarkWideTileResidualFused(session: {
  useWideTileResidualFusion?: boolean;
  retainQ4KMaterialization?: boolean;
  useWideTileQ4KDecode?: boolean;
  useWideTileQ4KPrefill?: boolean;
} | null | undefined, phase: 'prefill' | 'decode'): boolean;
