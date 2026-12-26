import type { DopplerConfigSchema } from "./schema/runtime/doppler.schema.js";
import type { TrainingSettingsSchema } from "./schema/training/training.schema.js";

export interface TrainingConfigSchema extends DopplerConfigSchema {
  training: TrainingSettingsSchema;
}

export interface TrainingConfigOverrides {
  model?: DopplerConfigSchema['model'];
  runtime?: Partial<DopplerConfigSchema['runtime']>;
  training?: Partial<TrainingSettingsSchema>;
}

export declare function createTrainingConfig(
  overrides?: TrainingConfigOverrides
): TrainingConfigSchema;

