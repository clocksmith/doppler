import { isWeightBuffer } from '../../../../gpu/weight-buffer.js';

/** @type {typeof import('./rmsnorm-fusion-gate.js').hasQ4KMaterialization} */
export function hasQ4KMaterialization(weight) {
  return isWeightBuffer(weight) && Boolean(weight.materializations?.q4k?.buffer);
}

/** @type {typeof import('./rmsnorm-fusion-gate.js').canUseRmsNormWideTileProjectionFusion} */
export function canUseRmsNormWideTileProjectionFusion(layerWeights, reusesSharedKV) {
  if (hasQ4KMaterialization(layerWeights?.qkvProj)) {
    return true;
  }
  if (!hasQ4KMaterialization(layerWeights?.qProj)) {
    return false;
  }
  if (reusesSharedKV) {
    return true;
  }
  return hasQ4KMaterialization(layerWeights?.kProj)
    && (layerWeights?.vProj == null || hasQ4KMaterialization(layerWeights.vProj));
}
