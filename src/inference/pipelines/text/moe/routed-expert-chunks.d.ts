import type { CommandRecorder } from '../../../../gpu/command-recorder.js';
import type { Tensor } from '../../../../gpu/tensor.js';
import type { QwenRouteExpertOptions } from './qwen-route-executor.js';
import type { DopplerLoader } from '../../../../loader/doppler-loader.js';
import type { Qwen35RoutedConfig } from "../../../../config/schema/runtime/loading.schema.js";
export interface RoutedExpertWave {
  ids: number[];
  routes: number[] | null;
  experts: number[] | null;
}

export declare function planRoutedExpertWaves(
  rawIndices: Uint32Array,
  numTokens: number,
  topK: number,
  capacity: number | undefined
): RoutedExpertWave[];

export declare function executeRoutedExpertChunks(
  options: Omit<QwenRouteExpertOptions, 'weights'>,
  loader: Pick<DopplerLoader, 'prepareRoutedExperts'> & Partial<Pick<DopplerLoader, 'recordRoutedReadback' | 'getRoutedExpertCapacity' | 'getResidentRoutedExpertWeights'>>,
  policy: Qwen35RoutedConfig,
  signal?: AbortSignal,
  recorder?: CommandRecorder | null
): Promise<Tensor>;
