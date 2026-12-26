import { isPlainObject } from './plain-object.js';

const SHA256_PATTERN = /^sha256:[0-9a-f]{64}$/;
const ID_PATTERN = /^[a-z][a-z0-9-]*$/;
const IDENTITY_KEYS = new Set(['id', 'digest']);

/** @type {import('./contract-validation.js').requireObject} */
export function requireObject(value, label, errors) {
  if (!isPlainObject(value)) {
    errors.push(`${label} must be an object.`);
    return false;
  }
  return true;
}

/** @type {import('./contract-validation.js').requireExactKeys} */
export function requireExactKeys(value, allowed, label, errors) {
  if (!isPlainObject(value)) return;
  for (const key of Object.keys(value)) {
    if (!allowed.has(key)) errors.push(`${label}.${key} is not allowed.`);
  }
}

/** @type {import('./contract-validation.js').requireString} */
export function requireString(value, label, errors) {
  if (typeof value !== 'string' || !value.trim()) errors.push(`${label} must be a non-empty string.`);
}

/** @type {import('./contract-validation.js').requireDigest} */
export function requireDigest(value, label, errors) {
  if (!SHA256_PATTERN.test(value || '')) errors.push(`${label} must be a SHA-256 digest.`);
}

/** @type {typeof import('./contract-validation.js').isSha256Digest} */
export function isSha256Digest(value) {
  return typeof value === 'string' && SHA256_PATTERN.test(value);
}

/** @type {typeof import('./contract-validation.js').requireId} */
export function requireId(value, label, errors) {
  if (!ID_PATTERN.test(String(value || ''))) errors.push(`${label} must be a kebab-case identifier.`);
}

/** @type {typeof import('./contract-validation.js').requireInstant} */
export function requireInstant(value, label, errors) {
  requireString(value, label, errors);
  if (typeof value !== 'string') return;
  const time = new Date(value).getTime();
  if (!Number.isFinite(time) || new Date(time).toISOString() !== value) {
    errors.push(`${label} must be an ISO instant.`);
  }
}

/** @type {typeof import('./contract-validation.js').requireIdentity} */
export function requireIdentity(value, label, errors) {
  if (!requireObject(value, label, errors)) return;
  requireExactKeys(value, IDENTITY_KEYS, label, errors);
  const identity = /** @type {{ id?: unknown, digest?: string }} */ (value);
  requireId(identity.id, `${label}.id`, errors);
  requireDigest(identity.digest, `${label}.digest`, errors);
}
