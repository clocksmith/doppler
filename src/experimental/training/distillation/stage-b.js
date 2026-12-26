import { resolve } from 'node:path';

import { runDistillationStage } from './stage-a.js';

/** @type {typeof import('./stage-b.js').runDistillationStageB} */
export async function runDistillationStageB(options) {
  const priorStage = /** @type {{ legacyArtifact?: { manifestPath?: string, manifestHash?: string } } | null} */ (options.priorStageResult || null);
  const stageAArtifact = options.stageAArtifact
    || priorStage?.legacyArtifact?.manifestPath
    || null;
  if (!stageAArtifact) {
    throw new Error('Distillation stage-b requires a Stage A artifact path.');
  }
  return runDistillationStage({
    ...options,
    stageAArtifact: resolve(String(stageAArtifact)),
    stageAArtifactHash: options.stageAArtifactHash
      || priorStage?.legacyArtifact?.manifestHash
      || null,
  });
}
