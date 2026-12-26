import { acquireBuffer, releaseBuffer, uploadData } from '../../memory/buffer-pool.js';
import { createTensor } from '../../gpu/tensor.js';
import { f16ToF32Array } from '../../inference/kv-cache/types.js';

/** @type {typeof import('./tensor-factory.js').createUploadedTensor} */
export function createUploadedTensor(data, dtype, shape, label, usage = undefined) {
  const buffer = acquireBuffer(data.byteLength, usage, label);
  try {
    uploadData(buffer, data);
    return createTensor(buffer, dtype, [...shape], label);
  } catch (error) {
    releaseBuffer(buffer);
    throw error;
  }
}

/** @type {typeof import('./tensor-factory.js').decodeFloatBuffer} */
export function decodeFloatBuffer(buffer, dtype) {
  return dtype === 'f16' ? f16ToF32Array(new Uint16Array(buffer)) : new Float32Array(buffer);
}

/** @type {typeof import('./tensor-factory.js').createF32Tensor} */
export function createF32Tensor(values, shape, label) {
  const data = values instanceof Float32Array ? values : new Float32Array(values);
  return createUploadedTensor(data, 'f32', shape, label);
}

/** @type {typeof import('./tensor-factory.js').createLossGradient} */
export function createLossGradient(loss, lossScale, label) {
  const lossElements = loss.shape.reduce((acc, value) => acc * value, 1);
  return createUploadedTensor(new Float32Array(lossElements).fill(lossScale), 'f32', [...loss.shape], label);
}
