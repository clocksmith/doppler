
import { isPlainObject } from '../formats/plain-object.js';

/** @type {typeof import('./command-validation.js').assertCommandRequestIsObject} */
export function assertCommandRequestIsObject(commandRequest, surface) {
  if (!isPlainObject(commandRequest)) {
    throw new Error(
      `${surface} command: request must be a non-null plain object.`
    );
  }
  return commandRequest;
}

/** @type {typeof import('./command-validation.js').normalizeCommandOptions} */
export function normalizeCommandOptions(options, surface) {
  if (options == null) return {};
  if (!isPlainObject(options)) {
    throw new Error(
      `${surface} command: options must be a plain object when provided.`
    );
  }
  return options;
}
