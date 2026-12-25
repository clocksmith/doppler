import type { TensorLocation } from '../loader-types.js';
import type { Inkling2PoolConfig } from '../../config/schema/runtime/loading.schema.js';

export type ReadShardRange = (shardIndex: number, offset: number, length: number) => Promise<ArrayBuffer | ArrayBufferView>;

/** Experts of one packed format. They share plane buffers because their planes have the same size. */
export interface ExpertGroupPlan {
  id: string;
  numExperts: number;
  layers: number[];
  planeBytes: number[];
  expertBytes: number;
  slots: number;
}

export interface ExpertPlane { location: TensorLocation; bytes: number; buffer: GPUBuffer }

export interface Inkling2ExpertPoolOptions {
  device: GPUDevice;
  tensorLocations: Map<string, TensorLocation>;
  readRange: ReadShardRange;
  config: Inkling2PoolConfig;
  /** The loader's buffer set, which releases the pool when the model unloads. */
  gpuBuffers: { add(buffer: GPUBuffer): unknown };
}

export interface Inkling2ExpertLayer {
  /** gate_up_proj, gate_up_proj_scale, down_proj and down_proj_scale, shared by every layer of the format. */
  planes: readonly GPUBuffer[];
  /** Outer scales per slot for gate_up_proj and down_proj; empty for formats without them. */
  amax: readonly GPUBuffer[];
  /** Makes every routed expert resident and returns the same routes as slot numbers. */
  place(indices: Uint32Array): Promise<Uint32Array>;
}

export interface Inkling2ExpertPoolStats {
  steps: number; requested: number; hits: number; misses: number; evictions: number; bytesRead: number; waitMs: number;
  /** Summed over ranges that overlap in time. */
  readMs: number;
  /** Time the calling thread spent handing bytes to the GPU queue. */
  uploadMs: number;
  groups: { id: string; slots: number; resident: number; total: number; bytes: number }[];
}

export declare function readTensorRange(readRange: ReadShardRange, location: TensorLocation, start: number, length: number): Promise<Uint8Array>;
export declare function planInkling2ExpertPool(
  tensorLocations: Map<string, TensorLocation>, limits: { cacheBytes: number; maxBindingBytes: number }
): ExpertGroupPlan[];

export declare class Inkling2ExpertPool {
  constructor(options: Inkling2ExpertPoolOptions);
  openLayer(layer: number, id: string, amax: readonly Float32Array[]): Inkling2ExpertLayer;
  getStats(): Inkling2ExpertPoolStats;
}
