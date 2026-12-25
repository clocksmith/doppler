// Narrow storage-tooling export for consumers that only need OPFS/manifest IO.
// Bundlers tree-shake away config/device/converter/etc. that the mega
// `dopplerx/tooling` barrel would otherwise pull in.

export {
  openModelStore,
  openModelReadSession,
  openModelStoreSession,
  writeShard,
  loadManifestFromStore,
  loadShard,
  loadTensorsFromStore,
  saveManifest,
  saveTensorsToStore,
  saveTokenizer,
  saveTokenizerModel,
  saveAuxFile,
  loadTokenizerFromStore,
  loadTokenizerModelFromStore,
  listFilesInStore,
  loadFileFromStore,
  streamFileFromStore,
  computeHash,
  deleteModel,
  listModels,
  modelExists,
  verifyIntegrity,
} from '../storage/shard-manager.js';
export { loadPersistentModelSource } from '../storage/model-cache.js';
export { verifyStoredSourceArtifact } from '../storage/source-artifact-store.js';
export { createHasher as createBlake3Hasher } from '../storage/blake3.js';
export { listRegisteredModels, registerModel, removeRegisteredModel } from '../storage/registry.js';
export { listStorageInventory, deleteStorageEntry, openModelDirectory } from '../storage/inventory.js';
export { formatBytes, getQuotaInfo } from '../storage/quota.js';
export { exportModelToDirectory } from '../storage/export.js';
export { ensureModelCached, ensureModelCachedSource } from '../tooling/opfs-cache.js';
export { createOpfsStore } from '../storage/backends/opfs-store.js';
export { createOpfsRangeReaders } from '../storage/backends/opfs-range-readers.js';
export { createArtifactStorageContext } from '../storage/artifact-storage-context.js';
export { downloadShardWithOptionalDistribution } from '../tooling/distribution-shard-transport.js';
export {
  buildManifestVersionSet,
  inspectModelDownloadResume,
} from '../storage/download/resume-inspection.js';
