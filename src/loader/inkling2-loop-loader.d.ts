import type { TensorLocation } from './loader-types.js';

export interface Inkling2GlobalWeights {
  embedNorm: GPUBuffer;
  finalInputQuery: GPUBuffer;
  messageInputQuery: GPUBuffer;
}

export interface Inkling2LoaderContext {
  tensorLocations: Map<string, TensorLocation>;
  loadTensor: (name: string, toGPU: boolean, silent: boolean, consumerRole?: string | null) => Promise<unknown>;
  assembleShardData: (location: TensorLocation, name: string) => Promise<Uint8Array>;
  streamShardToGpuBuffer?: (location: TensorLocation, name: string) => Promise<GPUBuffer>;
  canStreamRanges?: boolean;
  gpuBuffers: Set<GPUBuffer>;
  executionSchedule: {
    kind?: string;
    coreStart?: number;
    coreEnd?: number;
  } | null;
  layerTypes?: readonly string[] | null;
  hiddenSize?: number | null;
  /** Shared expert slots; absent, each layer loads all of its experts. */
  expertPool?: import('./experts/inkling2-expert-pool.js').Inkling2ExpertPool | null;
}

export declare function mergeInkling2MessageQueries(
  qmQueries: Float32Array,
  kvQueries: Float32Array,
  numCoreLayers: number,
  hiddenSize: number
): Float32Array;

export declare function loadInkling2GlobalWeights(
  ctx: Inkling2LoaderContext
): Promise<Inkling2GlobalWeights>;

export declare function loadInkling2LayerWeights(
  ctx: Inkling2LoaderContext,
  layerIdx: number
): Promise<Record<string, unknown>>;
