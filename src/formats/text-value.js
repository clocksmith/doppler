/** @type {typeof import('./text-value.js').trimmedText} */
export function trimmedText(value) {
  return typeof value === 'string' ? value.trim() : '';
}

/** @type {typeof import('./text-value.js').trimmedTextOrNull} */
export function trimmedTextOrNull(value) {
  return trimmedText(value) || null;
}

/** @type {typeof import('./text-value.js').stringifiedTextOrNull} */
export function stringifiedTextOrNull(value) {
  return value === undefined || value === null ? null : String(value).trim() || null;
}
