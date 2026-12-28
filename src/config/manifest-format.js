// The one place that turns a manifest file into what the runtime reads, and back.

/** The format this release writes and reads. */
export const RDRR_VERSION = 1;

// How a manifest file states its attention window. The runtime reads attention.slidingWindow and
// attention.slidingWindowSides; a file with a window states the two as one field instead:
//   window: { size: 512, sides: 'past' }      the last `size` tokens, ending with the token itself
//   window: { size: 257, sides: 'both' }      |query - key| < size
// A file without a window keeps slidingWindow: null, which every release reads.
// DopplerX 0.2.18 computed every such file measured under it (Gemma 3 270M and 1B, EmbeddingGemma) wrongly,
// without an error, once a prompt was longer than the window. It refuses a manifest without
// attention.slidingWindow, so a file written with `window` stops it.
// Manifests that carry slidingWindow are read as before.

const SIDES = ['past', 'both'];

/** @param {unknown} value @returns {value is Record<string, unknown>} */
const isRecord = (value) => !!value && typeof value === 'object' && !Array.isArray(value);

/** @param {string} modelId @param {string} problem */
function refuse(modelId, problem) {
  return new Error(`Manifest "${modelId}": inference.attention.window ${problem}`);
}

/** @param {Record<string, unknown>} manifest @param {Record<string, unknown>} attention */
function withAttention(manifest, attention) {
  const inference = /** @type {Record<string, unknown>} */ (manifest.inference);
  return { ...manifest, inference: { ...inference, attention } };
}

// Looked at before anything is interpreted: a later format may mean something this release does not know.
/** @param {unknown} manifest */
function assertKnownVersion(manifest) {
  const version = isRecord(manifest) ? manifest.version : undefined;
  if (version === undefined || (typeof version === 'string' ? Number(version) : version) === RDRR_VERSION) return;
  throw new Error(
    `Manifest "${isRecord(manifest) ? manifest.modelId ?? 'unknown' : 'unknown'}" has format version ${JSON.stringify(version)}; ` +
    `this release of Doppler reads version ${RDRR_VERSION}. A newer release may read it.`
  );
}

/** @param {unknown} manifest */
function findAttention(manifest) {
  const inference = isRecord(manifest) ? manifest.inference : null;
  const attention = isRecord(inference) ? inference.attention : null;
  return isRecord(attention) ? attention : null;
}

/** @type {typeof import('./manifest-format.js').readManifestFormat} */
export function readManifestFormat(manifest) {
  assertKnownVersion(manifest);
  const attention = findAttention(manifest);
  if (!attention || attention.window === undefined) return manifest;
  const record = /** @type {Record<string, unknown>} */ (/** @type {unknown} */ (manifest));
  const modelId = String(record.modelId ?? 'unknown');
  const { window, ...rest } = attention;
  for (const field of ['slidingWindow', 'slidingWindowSides']) {
    if (rest[field] !== undefined) throw refuse(modelId, `and inference.attention.${field} state the same thing; keep only window.`);
  }
  if (!isRecord(window)) throw refuse(modelId, 'must be { size, sides }. A model without a window states slidingWindow: null instead.');
  const { size, sides, ...unknown } = window;
  if (Object.keys(unknown).length > 0) throw refuse(modelId, `has unknown fields: ${Object.keys(unknown).join(', ')}.`);
  if (!Number.isSafeInteger(size) || Number(size) < 1) throw refuse(modelId, `size must be a positive integer; got ${JSON.stringify(size)}.`);
  if (typeof sides !== 'string' || !SIDES.includes(sides)) throw refuse(modelId, `sides must be "past" or "both"; got ${JSON.stringify(sides)}.`);
  // A missing slidingWindowSides already means "past", and every earlier manifest leaves it out.
  return /** @type {any} */ (withAttention(record, {
    ...rest, slidingWindow: size, ...(sides === 'both' ? { slidingWindowSides: sides } : {}),
  }));
}

/** @type {typeof import('./manifest-format.js').writeManifestFormat} */
export function writeManifestFormat(manifest) {
  const attention = findAttention(manifest);
  if (attention?.window !== undefined) {
    readManifestFormat(manifest);
    return manifest;
  }
  if (!attention || attention.slidingWindow == null) return manifest;
  const { slidingWindow, slidingWindowSides, ...rest } = attention;
  const written = withAttention(/** @type {any} */ (manifest), {
    ...rest, window: { size: slidingWindow, sides: slidingWindowSides ?? 'past' },
  });
  readManifestFormat(written);
  return /** @type {any} */ (written);
}
