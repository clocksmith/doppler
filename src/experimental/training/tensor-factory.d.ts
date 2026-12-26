import type { Tensor, TensorDType } from '../../gpu/tensor.js';

export declare function createUploadedTensor(
  data: ArrayBufferView,
  dtype: TensorDType,
  shape: number[],
  label: string,
  usage?: number | undefined
): Tensor;

export declare function decodeFloatBuffer(buffer: ArrayBuffer, dtype: string): Float32Array;

export declare function createF32Tensor(values: ArrayLike<number>, shape: number[], label: string): Tensor;
