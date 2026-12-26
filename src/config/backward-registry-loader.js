import backwardRegistry from './kernels/backward-registry.json' with { type: 'json' };
import { validateBackwardRegistry } from "./schema/training/backward-registry.schema.js";

/**
 * @param {object} value
 */
function deepFreeze(value, seen = new WeakSet()) {
  if (!value || typeof value !== 'object' || seen.has(value)) {
    return value;
  }
  seen.add(value);
  for (const entry of Object.values(value)) {
    deepFreeze(entry, seen);
  }
  return Object.freeze(value);
}

const backwardRegistryData = deepFreeze(
  validateBackwardRegistry(structuredClone(backwardRegistry))
);

export function loadBackwardRegistry() {
  return backwardRegistryData;
}
