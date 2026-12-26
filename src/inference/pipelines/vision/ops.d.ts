import type { Tensor } from '../../../gpu/tensor.js';
import type { WeightBuffer } from '../../../gpu/weight-buffer.js';

export interface VisionMatrixShape {
  M: number;
  K: number;
  N: number;
  bias?: Tensor | null;
}

export declare function doLayerNorm(
  input: GPUBuffer,
  weight: GPUBuffer,
  bias: GPUBuffer | null | undefined,
  opts: { seqLen: number; hiddenSize: number; eps: number }
): Promise<GPUBuffer>;

export declare function doMatmul(
  input: GPUBuffer,
  weight: GPUBuffer | WeightBuffer,
  opts: VisionMatrixShape
): Promise<GPUBuffer>;

export declare function doGelu(
  input: GPUBuffer,
  opts: { count: number }
): Promise<GPUBuffer>;

export declare function doResidualAdd(
  left: GPUBuffer,
  right: GPUBuffer,
  opts: { count: number }
): Promise<GPUBuffer>;
