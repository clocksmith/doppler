import type { SourceTensorDescriptor } from './source-tensor-rules.js';

export interface SourceRotaryFrequencyPolicy {
  match: string;
  expectedMatches: number;
}

export declare function readSourceRotaryFrequencies(
  tensors: SourceTensorDescriptor[],
  policy: SourceRotaryFrequencyPolicy | null,
  readTensor: (tensor: SourceTensorDescriptor) => Promise<ArrayBuffer>
): Promise<number[] | null>;

/** Sets `converterConfig.inference.rope.ropeInverseFrequencies` from the checkpoint or its Llama 3 rope scaling. */
export declare function applySourceRotaryFrequencies(
  converterConfig: {
    sourceRotaryFrequencies?: SourceRotaryFrequencyPolicy | null;
    inference?: { rope?: { ropeInverseFrequencies?: number[] | null } };
  },
  config: Record<string, unknown>,
  tensors: SourceTensorDescriptor[],
  readTensor: (tensor: SourceTensorDescriptor) => Promise<ArrayBuffer>
): Promise<void>;
