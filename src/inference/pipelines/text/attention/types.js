

import { getConstantVectorBuffer } from '../../../../gpu/constant-buffer.js';

// ============================================================================
// Debug Helpers
// ============================================================================


/** @type {typeof import('./types.js').shouldDebugLayer} */
export function shouldDebugLayer(layerIdx, debugLayers) {
  if (debugLayers === null) return false;
  if (debugLayers === undefined || debugLayers.length === 0) {
    // Backward compat: default to layer 0 only
    return layerIdx === 0;
  }
  return debugLayers.includes(layerIdx);
}


// ============================================================================
// Q/K Norm Cache
// ============================================================================


/** @type {typeof import('./types.js').getQKNormOnesBuffer} */
export function getQKNormOnesBuffer(headDim) {
  return getConstantVectorBuffer(headDim, 1, 'qk_norm_ones');
}

/** @type {typeof import('./types.js').getQKNormZerosBuffer} */
export function getQKNormZerosBuffer(size) {
  return getConstantVectorBuffer(size, 0, 'qk_norm_zeros');
}
