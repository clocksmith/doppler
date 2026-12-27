

import { RDRR_VERSION } from './types.js';
import { writeManifestFormat } from '../../config/manifest-format.js';
import { validateManifest } from './validation.js';
import { createDopplerError, ERROR_CODES } from '../../errors/doppler-error.js';

/** @type {typeof import('./manifest.js').generateShardFilename} */
export function generateShardFilename(index) {
  return `shard_${String(index).padStart(5, '0')}.bin`;
}

/** @type {typeof import('./manifest.js').createManifest} */
export function createManifest(options) {
  const manifest = {
    version: RDRR_VERSION,
    modelId: options.modelId,
    modelType: options.modelType,
    quantization: options.quantization,
    quantizationInfo: options.quantizationInfo,
    artifactIdentity: options.artifactIdentity,
    weightsRef: options.weightsRef,
    hashAlgorithm: options.hashAlgorithm,
    architecture: options.architecture,
    groups: options.groups,
    shards: options.shards,
    totalSize: options.totalSize,
    tensorsFile: options.tensorsFile,
    tensorCount: options.tensorCount,
    tokenizer: options.tokenizer,
    moeConfig: options.moeConfig,
    config: options.config,
    conversion: options.conversion,
    blake3Full: options.blake3Full,
    metadata: options.metadata,
    integrityExtensions: options.integrityExtensions,
    inference: options.inference,
  };

  const validation = validateManifest(manifest);
  if (!validation.valid) {
    throw createDopplerError(
      ERROR_CODES.LOADER_MANIFEST_INVALID,
      `Created invalid manifest:\n  - ${validation.errors.join('\n  - ')}`
    );
  }

  return /** @type {import('./types.js').RDRRManifest} */ (/** @type {unknown} */ (manifest));
}

/** @type {typeof import('./manifest.js').serializeManifest} */
export function serializeManifest(manifest) {
  return JSON.stringify(writeManifestFormat(manifest), null, 2);
}

/** @type {typeof import('./manifest.js').getManifestUrl} */
export function getManifestUrl(baseUrl) {
  const base = baseUrl.replace(/\/$/, '');
  return `${base}/manifest.json`;
}
