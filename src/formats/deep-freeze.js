// Stops at a value that is already frozen, even if its contents are not.
/** @type {typeof import('./deep-freeze.js').deepFreeze} */
export function deepFreeze(value) {
  if (!value || typeof value !== 'object' || Object.isFrozen(value)) return value;
  Object.freeze(value);
  for (const entry of Object.values(value)) deepFreeze(entry);
  return value;
}

// Visits everything, including the contents of values that are already frozen.
/** @type {typeof import('./deep-freeze.js').deepFreezeAll} */
export function deepFreezeAll(value, seen = new WeakSet()) {
  if (!value || typeof value !== 'object' || seen.has(value)) return value;
  seen.add(value);
  for (const entry of Object.values(value)) deepFreezeAll(entry, seen);
  return Object.freeze(value);
}
