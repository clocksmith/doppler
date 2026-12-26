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
  /** The weight layer of every execution step of one token, in order. A looped layer appears once for each pass. */
  layerOrder: readonly number[];
  /** The loader's buffer set, which releases the pool when the model unloads. */
  gpuBuffers: { add(buffer: GPUBuffer): unknown };
}

export interface ResidentExpert {
  slot: number;
  layer: number;
  /** The visit of its layer that last used it. */
  visit: number;
}

/** Where execution stands in the layer order, and how often each layer has run. */
export interface LayerClock {
  enter(layer: number): void;
  visit(layer: number): number;
  /** Steps until the layer runs again; the order repeats for every token or prompt chunk. */
  stepsUntil(layer: number): number;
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
  /** Summed over experts that are read at the same time. */
  readMs: number;
  /** Time to hand an expert's bytes to the GPU queue, waiting for its upload buffer included. Summed the same way. */
  uploadMs: number;
  groups: { id: string; slots: number; resident: number; total: number; bytes: number }[];
}

export declare function readTensorRange(readRange: ReadShardRange, location: TensorLocation, start: number, length: number): Promise<Uint8Array>;
export declare function planInkling2ExpertPool(
  tensorLocations: Map<string, TensorLocation>, limits: { cacheBytes: number; maxBindingBytes: number }
): ExpertGroupPlan[];

/** One reused upload buffer, in place of the fresh memory that each queue.writeBuffer call takes. */
export interface ExpertUpload {
  send(parts: readonly { data: Uint8Array; buffer: GPUBuffer; offset: number }[]): Promise<void>;
  close(): void;
}

export declare function createExpertUpload(device: GPUDevice, size: number): ExpertUpload;
export declare function createLayerClock(layerOrder: readonly number[]): LayerClock;

export declare class Inkling2ExpertPool {
  constructor(options: Inkling2ExpertPoolOptions);
  openLayer(layer: number, id: string, amax: readonly Float32Array[]): Inkling2ExpertLayer;
  getStats(): Inkling2ExpertPoolStats;
  /** Frees the upload buffers; the loader's buffer set frees the rest. */
  close(): void;
}
