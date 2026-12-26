import backwardRegistry from './kernels/backward-registry.json' with { type: 'json' };
import { validateBackwardRegistry } from "./schema/training/backward-registry.schema.js";
import { deepFreezeAll } from '../formats/deep-freeze.js';

const backwardRegistryData = deepFreezeAll(
  validateBackwardRegistry(structuredClone(backwardRegistry))
);

export function loadBackwardRegistry() {
  return backwardRegistryData;
}
