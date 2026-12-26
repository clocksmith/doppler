const TEXT_ENCODER = new TextEncoder();

/** @type {typeof import('./encode-utf8.js').encodeUtf8} */
export function encodeUtf8(value) {
  return TEXT_ENCODER.encode(String(value ?? ''));
}
