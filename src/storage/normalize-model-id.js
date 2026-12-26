/** @type {typeof import('./normalize-model-id.js').normalizeModelId} */
export function normalizeModelId(modelId) {
  return String(modelId).replace(/[^a-zA-Z0-9_-]/g, '_');
}
