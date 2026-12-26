import type { Tensor } from '../../../gpu/tensor.js';
import type { WeightBuffer } from '../../../gpu/weight-buffer.js';

export interface VisionMergerWeights {
  mergerMlp0Weight?: GPUBuffer | WeightBuffer;
  mergerMlp0Bias?: Tensor;
  mergerMlp2Weight?: GPUBuffer | WeightBuffer;
  mergerMlp2Bias?: Tensor;
  'visual.merger.mlp.0.weight'?: GPUBuffer | WeightBuffer;
  'visual.merger.mlp.0.bias'?: Tensor;
  'visual.merger.mlp.2.weight'?: GPUBuffer | WeightBuffer;
  'visual.merger.mlp.2.bias'?: Tensor;
}

export declare function spatialMergeProject(params: {
  input: GPUBuffer;
  gridHeight: number;
  gridWidth: number;
  hiddenSize: number;
  outHiddenSize: number;
  spatialMergeSize: number;
  weights: VisionMergerWeights;
}): Promise<GPUBuffer>;
