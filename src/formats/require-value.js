import { isPlainObject } from './plain-object.js';

/** @type {typeof import('./require-value.js').requirePlainObject} */
export function requirePlainObject(value, label) {
  if (!isPlainObject(value)) throw new Error(`${label} must be an object.`);
  return value;
}

/** @type {typeof import('./require-value.js').requireNonEmptyString} */
export function requireNonEmptyString(value, label) {
  if (typeof value !== 'string' || !value.trim()) throw new Error(`${label} must be a non-empty string.`);
  return value;
}

/** @type {typeof import('./require-value.js').requirePositiveInteger} */
export function requirePositiveInteger(value, label) {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 1) {
    throw new Error(`${label} must be a positive integer.`);
  }
  return value;
}

/** @type {typeof import('./require-value.js').parsePositiveInteger} */
export function parsePositiveInteger(value, label) {
  return requirePositiveInteger(Number(value), label);
}

/** @type {typeof import('./require-value.js').floorPositiveInteger} */
export function floorPositiveInteger(value, label) {
  return requirePositiveInteger(Math.floor(Number(value)), label);
}

/** @type {typeof import('./require-value.js').parseFiniteNumber} */
export function parseFiniteNumber(value, label) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) throw new Error(`${label} must be finite.`);
  return parsed;
}

/** @type {typeof import('./require-value.js').requireText} */
export function requireText(value, label) {
  if (typeof value !== 'string' || !value.trim()) throw new Error(`${label} is required.`);
  return value.trim();
}

/** @type {typeof import('./require-value.js').finiteNumberOr} */
export function finiteNumberOr(value, fallback) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

/** @type {typeof import('./require-value.js').trimmedText} */
export function trimmedText(value) {
  return typeof value === 'string' ? value.trim() : '';
}

/** @type {typeof import('./require-value.js').trimmedTextOrNull} */
export function trimmedTextOrNull(value) {
  return trimmedText(value) || null;
}

/** @type {typeof import('./require-value.js').stringifiedTextOrNull} */
export function stringifiedTextOrNull(value) {
  return value === undefined || value === null ? null : String(value).trim() || null;
}
