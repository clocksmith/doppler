export declare function isTensorLike(value: unknown): value is import('../../gpu/tensor.js').Tensor;
export declare function readLogitsRows(
  logitsTensor: import('../../gpu/tensor.js').Tensor, label: string
): Promise<{ rows: number; cols: number; slices: Float32Array[] }>;
export declare function argmax(values: ArrayLike<number>): number;
export declare function softmax(values: ArrayLike<number>, temperature?: number): Float32Array;
