import { stableSortObject } from './stable-sort-object.js';
import { sha256Hex } from './sha256.js';

// Preserve the existing sorted-object JSON encoding, including JSON.stringify's
// integer-key ordering and coercions. It is distinct from canonicalizeJson.
/** @type {import('./sorted-json.js').hashSortedJson} */
export function hashSortedJson(value) {
  return `sha256:${sha256Hex(JSON.stringify(stableSortObject(value)))}`;
}

/** @type {typeof import('./sorted-json.js').sortedJson} */
export function sortedJson(value) {
  return JSON.stringify(stableSortObject(value)) ?? 'null';
}

/** @type {typeof import('./sorted-json.js').sortedJsonEqual} */
export function sortedJsonEqual(left, right) {
  return JSON.stringify(stableSortObject(left)) === JSON.stringify(stableSortObject(right));
}
