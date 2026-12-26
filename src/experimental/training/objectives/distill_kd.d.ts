import type { Tensor } from '../../../gpu/tensor.js';
import type { TrainingConfigSchema } from '../../../config/training-defaults.d.ts';
import type { TrainingObjective } from './base.js';

export interface DistillKdObjectiveOptions {
  crossEntropyLoss?: (
    logits: Tensor,
    targets: Tensor,
    config: TrainingConfigSchema,
    tape: unknown
  ) => Promise<Tensor>;
}

export declare function createDistillKdObjective(
  options?: DistillKdObjectiveOptions
): TrainingObjective;

export declare function createGradientTensor(values: ArrayLike<number>, shape: number[], dtype: string, label: string): Tensor;

export declare function allowHintFallback(config: unknown, batch: unknown): boolean;

export declare const DISTILL_LOGIT_FALLBACK: number;
