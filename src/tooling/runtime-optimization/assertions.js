import { isPlainObject } from '../../formats/plain-object.js';

/** @type {typeof import('./assertions.js').assertObject} */
export function assertObject(value, label) {
  if (!isPlainObject(value)) {
    throw new Error(`runtime optimization: ${label} must be an object.`);
  }
  return value;
}

/** @type {typeof import('./assertions.js').assertExactKeys} */
export function assertExactKeys(value, keys, label) {
  const allowed = new Set(keys);
  for (const key of Object.keys(value)) {
    if (!allowed.has(key)) {
      throw new Error(`runtime optimization: ${label}.${key} is not supported.`);
    }
  }
}

/** @type {typeof import('./assertions.js').assertString} */
export function assertString(value, label) {
  if (typeof value !== 'string' || !value.trim()) {
    throw new Error(`runtime optimization: ${label} must be a non-empty string.`);
  }
  return value.trim();
}

/** @type {typeof import('./assertions.js').assertIntegerRange} */
export function assertIntegerRange(value, label, minimum, maximum) {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < minimum || value > maximum) {
    throw new Error(
      `runtime optimization: ${label} must be an integer in [${minimum}, ${maximum}].`
    );
  }
  return value;
}
