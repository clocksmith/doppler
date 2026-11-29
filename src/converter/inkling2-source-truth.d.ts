import type { SourceTruthForgeReceipt } from './source-truth-forge.js';
import type {
  Inkling2LoopSourceConfig,
  Inkling2HeaderTensorInfo,
  Inkling2SourceHeaderValidation,
} from './inkling2-loop-source.js';

export declare function forgeInkling2SourceTruth(
  config: Inkling2LoopSourceConfig,
  headerTensors: Record<string, Inkling2HeaderTensorInfo>,
  options?: {
    modelId?: string;
    checkpointId?: string;
    repository?: string;
    revision?: string;
    configHash?: string;
    headersHash?: string;
  }
): {
  receipt: SourceTruthForgeReceipt;
  validation: Inkling2SourceHeaderValidation;
};
