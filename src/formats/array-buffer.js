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
