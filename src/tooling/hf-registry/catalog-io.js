import { isPlainObject } from '../../formats/plain-object.js';
import fs from 'node:fs/promises';
import { existsSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { trimmedText } from '../../formats/require-value.js';

export function resolveExternalModelsRoot() {
  const envRoot = trimmedText(process.env.DOPPLER_EXTERNAL_MODELS_ROOT);
  if (envRoot) {
    return envRoot;
  }
  for (const candidate of ['/Volumes/models', '/Volumes/models2']) {
    if (existsSync(candidate)) {
      return candidate;
    }
  }
  try {
    return path.join('/media', os.userInfo().username, 'models');
  } catch (error) {
    if (error.code !== 'ERR_SYSTEM_ERROR' || error.info?.code !== 'ENOENT') throw error;
    return '/media/models';
  }
}

export { isPlainObject };


/** @type {typeof import('./catalog-io.js').ensureCatalogPayload} */
export function ensureCatalogPayload(payload, label = 'catalog') {
  if (!isPlainObject(payload) || !Array.isArray(payload.models)) {
    throw new Error(`${label} payload must be an object with a models array.`);
  }
  return /** @type {Record<string, unknown> & { models: unknown[] }} */ (payload);
}

/** @type {typeof import('./catalog-io.js').loadJsonFile} */
export async function loadJsonFile(filePath, label = filePath) {
  const raw = await fs.readFile(filePath, 'utf8');
  const payload = JSON.parse(raw);
  return ensureCatalogPayload(payload, label);
}

/** @type {typeof import('./catalog-io.js').writeJsonFile} */
export async function writeJsonFile(filePath, payload) {
  await fs.writeFile(filePath, `${JSON.stringify(payload, null, 2)}\n`, 'utf8');
}

/** @type {typeof import('./catalog-io.js').collectDuplicateModelIds} */
export function collectDuplicateModelIds(models) {
  const seen = new Set();
  const duplicates = new Set();
  for (const model of models || []) {
    const modelId = trimmedText(/** @type {{ modelId?: unknown } | null} */ (model)?.modelId);
    if (!modelId) continue;
    if (seen.has(modelId)) {
      duplicates.add(modelId);
      continue;
    }
    seen.add(modelId);
  }
  return [...duplicates].sort((a, b) => a.localeCompare(b));
}

/** @type {typeof import('./catalog-io.js').findCatalogEntry} */
export function findCatalogEntry(payload, modelId) {
  const models = Array.isArray(payload?.models) ? payload.models : [];
  const needle = trimmedText(modelId);
  return models.find((entry) => trimmedText(/** @type {{ modelId?: unknown } | null} */ (entry)?.modelId) === needle) || null;
}
