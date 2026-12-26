import { resolveKernelConfig as resolveSchema } from "../schema/execution/kernel-registry.schema.js";
export { mergeBindings } from "../schema/execution/kernel-registry.schema.js";
import { loadJson } from '../../formats/load-json.js';
import defaultKernelRegistry from './registry.json' with { type: 'json' };
import { deepFreezeAll } from '../../formats/deep-freeze.js';

let cachedRegistry = null;

let registryUrl = null;

export function setRegistryUrl(url) {
  registryUrl = url;
  cachedRegistry = null;
}

export async function getRegistry() {
  if (cachedRegistry) {
    return cachedRegistry;
  }

  const raw = registryUrl
    ? await loadJson(registryUrl, import.meta.url, 'Failed to load kernel registry')
    : structuredClone(defaultKernelRegistry);
  cachedRegistry = deepFreezeAll(raw);
  return cachedRegistry;
}

function getRegistrySync() {
  if (!cachedRegistry) {
    throw new Error('Kernel registry not loaded. Call await getRegistry() first.');
  }
  return cachedRegistry;
}

export function clearRegistryCache() {
  cachedRegistry = null;
}

function getOperation(operation) {
  const registry = getRegistrySync();
  return registry.operations[operation];
}

function getVariant(operation, variant) {
  const op = getOperation(operation);
  return op?.variants[variant];
}

export function resolveKernelConfig(operation, variant) {
  const opSchema = getOperation(operation);
  const variantSchema = getVariant(operation, variant);

  if (!opSchema || !variantSchema) {
    return null;
  }

  return resolveSchema(operation, variant, opSchema, variantSchema);
}
