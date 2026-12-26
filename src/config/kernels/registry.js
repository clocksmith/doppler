import { resolveKernelConfig as resolveSchema } from "../schema/execution/kernel-registry.schema.js";
export { mergeBindings } from "../schema/execution/kernel-registry.schema.js";
import { loadJson } from '../../formats/load-json.js';
import defaultKernelRegistry from './registry.json' with { type: 'json' };
import { deepFreezeAll } from '../../formats/deep-freeze.js';

/**
 * @type {import('../schema/execution/kernel-registry.schema.js').KernelRegistrySchema | null}
 */
let cachedRegistry = null;

/**
 * @type {string | null}
 */
let registryUrl = null;

/** @type {typeof import('./registry.js').setRegistryUrl} */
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
  cachedRegistry = /** @type {import('../schema/execution/kernel-registry.schema.js').KernelRegistrySchema} */ (deepFreezeAll(raw));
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

/**
 * @param {string} operation
 */
function getOperation(operation) {
  const registry = getRegistrySync();
  return registry.operations[operation];
}

/**
 * @param {string} operation
 * @param {string} variant
 */
function getVariant(operation, variant) {
  const op = getOperation(operation);
  return op?.variants[variant];
}

/** @type {typeof import('./registry.js').resolveKernelConfig} */
export function resolveKernelConfig(operation, variant) {
  const opSchema = getOperation(operation);
  const variantSchema = getVariant(operation, variant);

  if (!opSchema || !variantSchema) {
    return null;
  }

  return resolveSchema(operation, variant, opSchema, variantSchema);
}
