import type { ExpertPreparationConfigSchema } from "../../config/schema/runtime/loading.schema.js";
import type { ModelLoadOwner } from '../model-load.js';
import type { LoadOptions } from '../loader-types.js';

export interface ExpertPreparationReceipt {
  mode: ExpertPreparationConfigSchema['mode'];
  status: 'deferred' | 'pending' | 'running' | 'complete' | 'cancelled' | 'failed';
  layerCount: number | null;
  preparedBanks: number;
  expertsPerBank: number;
}

export interface ExpertPreparationController {
  readonly interleaveWithLayers: boolean;
  begin(layerRange: readonly [number, number], options: Pick<LoadOptions, 'signal'>): void;
  prepareLayer(layer: number, options: Pick<LoadOptions, 'signal' | 'onProgress'>): Promise<void>;
  finish(options: Pick<LoadOptions, 'signal'>): Promise<void>;
  abort(error: unknown, options: Pick<LoadOptions, 'signal'>): Promise<unknown>;
  prepareAll(layerRange: readonly [number, number], options: Pick<LoadOptions, 'signal' | 'onProgress'>): Promise<void>;
}

export declare function createExpertPreparation(
  loader: ModelLoadOwner,
  policy: ExpertPreparationConfigSchema
): ExpertPreparationController;
