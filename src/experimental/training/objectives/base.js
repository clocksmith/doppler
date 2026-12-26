/**
 * @template T
 * @param {T | null | undefined} value
 * @param {string} label
 */
function asOptionalFunction(value, label) {
  if (value == null) return null;
  if (typeof value !== 'function') {
    throw new Error(`Training objective: ${label} must be a function when provided.`);
  }
  return value;
}

/** @type {typeof import('./base.js').createTrainingObjective} */
export function createTrainingObjective(definition = {}) {
  if (!definition || typeof definition !== 'object' || Array.isArray(definition)) {
    throw new Error('Training objective must be an object.');
  }
  const name = typeof definition.name === 'string' && definition.name.trim()
    ? definition.name.trim()
    : 'objective';
  const forward = asOptionalFunction(definition.forward, 'forward');
  const computeLoss = asOptionalFunction(definition.computeLoss, 'computeLoss');
  if (!forward || !computeLoss) {
    throw new Error('Training objective requires forward() and computeLoss().');
  }

  return /** @type {import('./base.js').TrainingObjective} */ (/** @type {unknown} */ (Object.freeze({
    name,
    prepareBatch: asOptionalFunction(definition.prepareBatch, 'prepareBatch'),
    forward,
    computeLoss,
    backwardTargets: asOptionalFunction(definition.backwardTargets, 'backwardTargets'),
    metrics: asOptionalFunction(definition.metrics, 'metrics'),
    cleanup: asOptionalFunction(definition.cleanup, 'cleanup'),
  })));
}

/** @type {typeof import('./base.js').isTrainingObjective} */
export function isTrainingObjective(value) {
  return !!value
    && typeof value === 'object'
    && typeof /** @type {Record<string, unknown>} */ (value).forward === 'function'
    && typeof /** @type {Record<string, unknown>} */ (value).computeLoss === 'function';
}
