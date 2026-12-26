import { computeCanonicalSha256 } from "../../formats/canonical-hash.js";

// Observation encoding only. This does not perform model tensor arithmetic.
/**
 * @param {any} value
 * @returns {any}
 */
function observation(value) {
  if (ArrayBuffer.isView(value)) return Array.from(/** @type {ArrayLike<number>} */ (/** @type {unknown} */ (value)));
  if (Array.isArray(value)) return value.map(observation);
  if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, observation(item)]));
  return value;
}

/** @type {typeof import('./capsule-sequence-receipt.js').hashCapsuleSequenceInput} */
export function hashCapsuleSequenceInput(sequence, options) {
  const { signal, ...request } = options;
  return computeCanonicalSha256(observation({ sequence, options: request }));
}

/** @type {typeof import('./capsule-sequence-receipt.js').hashCapsuleSequenceOutput} */
export function hashCapsuleSequenceOutput(result) {
  const { phase, receipt, dopplerProviderReceipt, ...output } = result;
  return computeCanonicalSha256(observation(output));
}
