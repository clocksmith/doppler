

/**
 * @param {string} text
 * @param {string} label
 */
function parseJson(text, label) {
  try {
    return JSON.parse(text);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new Error(`[${label}] Failed to parse JSON: ${message}`);
  }
}

/** @type {typeof import('./types.js').parseConfigJsonText} */
export function parseConfigJsonText(text) {
  return parseJson(text, 'config.json');
}

/** @type {typeof import('./types.js').parseTokenizerConfigJsonText} */
export function parseTokenizerConfigJsonText(text) {
  return parseJson(text, 'tokenizer_config.json');
}

/** @type {typeof import('./types.js').parseTokenizerJsonText} */
export function parseTokenizerJsonText(text) {
  return parseJson(text, 'tokenizer.json');
}
