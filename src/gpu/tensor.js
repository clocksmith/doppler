import { selectRuleValue } from '../rules/rule-registry.js';

// Representation is local to this tensor. It never changes weight dtypes or
// consults a session/global precision setting.
/**
 * @param {string} dtype
 * @param {import('./tensor.js').TensorRepresentation | null | undefined} representation
 */
function pairedRepresentation(dtype, representation) {
  if (representation !== undefined && (representation === null || typeof representation !== 'object' || Array.isArray(representation))) {
    throw new TypeError('Tensor representation must be an explicit metadata object.');
  }
  if (representation === undefined || (representation?.precision === undefined
    && representation?.components === undefined && representation?.elementStrideBytes === undefined)) return false;
  if (dtype !== 'f32' || representation?.precision !== 'two-f32'
    || representation.components !== 2 || representation.elementStrideBytes !== 8) {
    throw new TypeError('Paired tensor representation requires f32 precision, two components and eight-byte stride.');
  }
  return true;
}

/** @type {typeof import('./tensor.js').createTensor} */
export function createTensor(buffer, dtype, shape, label, representation) {
  const paired = pairedRepresentation(dtype, representation);
  if (paired && (!Number.isSafeInteger(buffer?.size) || buffer.size < tensorBytes(shape, dtype, representation))) {
    throw new RangeError('Paired tensor buffer does not contain its declared bytes.');
  }
  const tensor = { buffer, dtype, shape: Object.freeze([...shape]), label };
  if (paired) Object.defineProperties(tensor, {
    precision: { value: 'two-f32', enumerable: true },
    components: { value: 2, enumerable: true },
    elementStrideBytes: { value: 8, enumerable: true },
  });
  return tensor;
}

// Physical storage word size; a paired element still consists of F32 words.
/** @type {typeof import('./tensor.js').dtypeBytes} */
export function dtypeBytes(dtype) {
  return dtype === 'f16' ? 2 : 4;
}

/** @type {typeof import('./tensor.js').tensorElementBytes} */
export function tensorElementBytes(dtype, representation) {
  return pairedRepresentation(dtype, representation) ? 8 : dtypeBytes(dtype);
}

/** @type {typeof import('./tensor.js').tensorBytes} */
export function tensorBytes(shape, dtype, representation) {
  const paired = pairedRepresentation(dtype, representation);
  if (paired && (!Array.isArray(shape) || shape.some(dimension => !Number.isSafeInteger(dimension) || dimension < 0))) {
    throw new RangeError('Paired tensor shape requires nonnegative safe integer dimensions.');
  }
  const bytes = shape.reduce((a, b) => a * b, 1) * tensorElementBytes(dtype, representation);
  if (paired && !Number.isSafeInteger(bytes)) throw new RangeError('Paired tensor byte size exceeds the safe integer range.');
  return bytes;
}

/** @type {typeof import('./tensor.js').inferOutputDtype} */
export function inferOutputDtype(a, b) {
  return selectRuleValue('shared', 'dtype', 'bothF16', { aDtype: a.dtype, bDtype: b.dtype });
}

// One value kept as two f32 numbers for extra precision.
export const PAIRED_F32 = Object.freeze({ precision: 'two-f32', components: 2, elementStrideBytes: 8 });

/** @type {typeof import('./tensor.js').resolveElementCount} */
export function resolveElementCount(tensor, countOverride) {
  if (typeof countOverride === 'number' && Number.isFinite(countOverride) && countOverride > 0) return Math.floor(countOverride);
  if (Array.isArray(tensor.shape) && tensor.shape.length > 0) {
    return tensor.shape.reduce((acc, value) => acc * value, 1);
  }
  return Math.floor(tensor.buffer.size / dtypeBytes(tensor.dtype));
}

/** @type {typeof import('./tensor.js').resolveLastDimension} */
export function resolveLastDimension(input, size) {
  if (size != null) return size;
  const shape = input?.shape;
  return Array.isArray(shape) && shape.length > 0 ? shape[shape.length - 1] : null;
}

/** @type {typeof import('./tensor.js').reshapeTensor} */
export function reshapeTensor(tensor, shape, label) {
  return createTensor(tensor.buffer, tensor.dtype, shape, label ?? tensor.label);
}
