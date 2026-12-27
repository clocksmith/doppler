import { isGgufBlockDtype } from './gguf/block-storage.js';

/** @type {readonly string[]} */
const Q4K_RUNTIME_DTYPES = Object.freeze(['q4k', 'f16', 'f32']);

/** @type {import('./weight-dtypes.js').runtimeWeightDtypes} */
export function runtimeWeightDtypes(storedDtype) {
  if (storedDtype === 'q4k') return Q4K_RUNTIME_DTYPES;
  if (isGgufBlockDtype(storedDtype)) return [storedDtype];
  throw new Error(`No packed weight storage named "${storedDtype}".`);
}
