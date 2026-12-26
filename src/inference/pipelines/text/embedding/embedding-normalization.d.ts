import type { CommandRecorder } from "../../../../gpu/command-recorder.js";
import type { ProbeConfigSchema, ProbeStage } from '../../../../config/schema/index.js';
import type { Tensor } from "../../../../gpu/tensor.js";
import type { WeightlessEmbeddingNormalization } from './embedding-contract.js';

export function finalizeEmbeddingOutput(
  tensor: Tensor,
  normalization: WeightlessEmbeddingNormalization | null,
  options: {
    recorder?: CommandRecorder | null;
    numTokens: number;
    hiddenSize: number;
    outputBuffer?: GPUBuffer | null;
    probeStage?: ProbeStage;
    debugProbes?: ProbeConfigSchema[] | null;
    operatorDiagnostics?: Record<string, unknown> | null;
  }
): Promise<Tensor>;
