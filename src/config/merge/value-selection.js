/** @type {typeof import('./value-selection.js').chooseNullish} */
export function chooseNullish(overrideValue, fallbackValue) {
  return overrideValue ?? fallbackValue;
}

/** @type {typeof import('./value-selection.js').chooseDefined} */
export function chooseDefined(overrideValue, fallbackValue) {
  return overrideValue !== undefined ? overrideValue : fallbackValue;
}

/** @type {typeof import('./value-selection.js').chooseDefinedWithSource} */
export function chooseDefinedWithSource(path, overrideValue, fallbackValue, sources) {
  const value = chooseDefined(overrideValue, fallbackValue);
  if (sources && typeof sources.set === 'function') {
    sources.set(
      path,
      overrideValue !== undefined ? 'runtime' : 'manifest',
    );
  }
  return value;
}

/** @type {typeof import('./value-selection.js').mergeShallowObject} */
export function mergeShallowObject(base, override) {
  if (override === undefined) {
    return base;
  }
  if (override === null || typeof override !== 'object' || Array.isArray(override)) {
    throw new Error(
      'DopplerConfigError: shallow object overrides must be plain objects when provided explicitly.'
    );
  }
  return { ...base, ...override };
}

/** @type {typeof import('./value-selection.js').mergeLayeredShallowObjects} */
export function mergeLayeredShallowObjects(...layers) {
  return layers.reduce((merged, layer) => mergeShallowObject(merged, layer), /** @type {any} */ ({}));
}

/** @type {typeof import('./value-selection.js').replaceSubtree} */
export function replaceSubtree(overrideValue, fallbackValue) {
  return chooseDefined(overrideValue, fallbackValue);
}
