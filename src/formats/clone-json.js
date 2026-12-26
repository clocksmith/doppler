/** @type {typeof import('./clone-json.js').cloneJsonValue} */
export function cloneJsonValue(value) {
  if (value == null) return value;
  if (typeof structuredClone === 'function') {
    return structuredClone(value);
  }
  return JSON.parse(JSON.stringify(value));
}
