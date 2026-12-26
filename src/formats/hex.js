/** @type {typeof import('./hex.js').bytesToHex} */
export function bytesToHex(bytes) {
  return Array.from(bytes, (value) => value.toString(16).padStart(2, '0')).join('');
}
