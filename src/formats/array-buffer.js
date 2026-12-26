/** @type {typeof import('./array-buffer.js').toArrayBuffer} */
export function toArrayBuffer(value, label) {
  if (value instanceof ArrayBuffer) {
    return value;
  }
  if (value instanceof Uint8Array) {
    return /** @type {ArrayBuffer} */ (value.buffer.slice(value.byteOffset, value.byteOffset + value.byteLength));
  }
  throw new Error(`${label} must return ArrayBuffer or Uint8Array.`);
}

/** @type {typeof import('./array-buffer.js').toUint8Array} */
export function toUint8Array(value, label) {
  if (value instanceof Uint8Array) return value;
  if (value instanceof ArrayBuffer) return new Uint8Array(value);
  throw new Error(`${label} must return ArrayBuffer or Uint8Array.`);
}
