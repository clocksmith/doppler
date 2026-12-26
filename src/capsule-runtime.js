export { DOPPLER_VERSION } from './version.js';
export { GENERATION_CONTRACT, GenerationError, resolveGenerationOptions, validateGenerationInput } from './config/generation-contract.js';
export { createDopplerRun, createDopplerRuntime, createForecastProgramFactory, RUN_CORE_VERSION, RUNTIME_CORE_VERSION } from './client/runtime/composition-root.js';
export { createFetchCapsuleArtifactStore } from './client/runtime/fetch-capsule-artifact-store.js';
export { createCapsuleStreamAccumulator, capsuleOperationSnapshots } from './client/runtime/capsule-operation-stream.js';
export { CHOICE_SCORING_CONTRACT, snapshotChoiceScoringRequest, validateChoiceScoringResult } from './config/choice-scoring.js';
export { TARGET_SEQUENCE_SCORING_CONTRACT, snapshotTargetSequenceScoringRequest, validateTargetSequenceScoreResult } from './config/target-sequence-scoring.js';
export { resolveEmbeddingBatchSemantics } from './config/embedding-contract.js';


import { createDopplerRun } from './client/runtime/composition-root.js';

/** @type {typeof import('./capsule-runtime.js').openCapsule} */
export function openCapsule(capsuleOrId, options = /** @type {Parameters<typeof import('./capsule-runtime.js').openCapsule>[1]} */ ({})) {
  const required = /** @type {const} */ (['device', 'artifactStore', 'trustedSigners', 'programFactory']);
  const missing = required.filter((field) => options[field] == null);
  if (missing.length > 0) {
    throw new Error(`Capsule runtime openCapsule() requires explicit ports: ${missing.join(', ')}.`);
  }
  const runtime = createDopplerRun({
    device: options.device,
    capsuleSource: options.capsuleSource ?? undefined,
    artifactStore: options.artifactStore,
    trustedSigners: options.trustedSigners,
    programFactory: options.programFactory,
    cache: options.verificationCache ?? null,
    observer: options.observer ?? null,
  });
  return runtime.openCapsule(capsuleOrId, options.session ?? {});
}
