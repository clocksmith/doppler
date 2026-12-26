/** @type {typeof import('./plain-object.js').isPlainObject} */
export function isPlainObject(value) {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}
