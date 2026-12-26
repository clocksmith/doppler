import { log } from '../debug/index.js';
import { isWeightBuffer } from '../gpu/weight-buffer.js';

/** @type {typeof import('./layer-weight-shape.js').toPositiveInt} */
export function toPositiveInt(value, label) {
  const num = Number(value);
  if (!Number.isFinite(num) || num <= 0) {
    if (value != null && label) {
      log.debug('LayerLoader', `toPositiveInt: invalid value for ${label}: ${String(value)}`);
    }
    return null;
  }
  return Math.trunc(num);
}

/** @type {typeof import('./layer-weight-shape.js').getWeightShape} */
export function getWeightShape(value) {
  if (!isWeightBuffer(value)) return null;
  if (!Array.isArray(value.shape)) {
    log.warn('LayerLoader', `getWeightShape: expected value.shape to be an array, got ${typeof value.shape}`);
    return null;
  }
  if (value.shape.length < 2) return null;
  const dim0 = toPositiveInt(value.shape[0], 'shape[0]');
  const dim1 = toPositiveInt(value.shape[1], 'shape[1]');
  if (dim0 === null || dim1 === null) {
    return null;
  }
  return [dim0, dim1];
}


/** @type {typeof import('./layer-weight-shape.js').getVectorElementCount} */
export function getVectorElementCount(shape, label) {
  if (!Array.isArray(shape) || shape.length === 0) {
    throw new Error(`[LayerLoader] ${label} requires a non-empty shape.`);
  }
  return shape.reduce((product, dim) => {
    if (!Number.isInteger(dim) || dim <= 0) {
      throw new Error(`[LayerLoader] ${label} has invalid shape dimension: ${String(dim)}.`);
    }
    return product * dim;
  }, 1);
}

