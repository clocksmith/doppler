
import { selectRuleValue } from '../rules/rule-registry.js';
import { tagBufferDtype } from '../gpu/weight-buffer.js';

export { float16ToFloat32 as f16ToF32 } from '../formats/float16.js';

/** @type {typeof import('./dtype-utils.js').convertBF16ToF32GPU} */
export async function convertBF16ToF32GPU(srcBuffer, numElements, name) {
  const { runBF16ToF32 } = await import('../gpu/kernels/cast.js');
  const resultTensor = await runBF16ToF32(srcBuffer, [numElements], name);
  return resultTensor.buffer;
}


/** @type {typeof import('./dtype-utils.js').shouldDequantizeToF16} */
export function shouldDequantizeToF16(location) {
  const role = location?.role;
  if (!role) {
    throw new Error('Tensor role is required to determine dequantization target.');
  }
  return selectRuleValue('loader', 'weights', 'dequantizeToF16', { role }) === true;
}


/**
 * @param {string} locationDtype
 * @param {string | null} outputDtype
 */
function normalizeBufferDtype(locationDtype, outputDtype) {
  const explicit = typeof outputDtype === 'string' ? outputDtype.toLowerCase() : null;
  if (explicit) {
    return explicit;
  }
  const location = typeof locationDtype === 'string' ? locationDtype.toUpperCase() : null;
  if (!location) {
    return null;
  }
  return selectRuleValue('loader', 'weights', 'floatLocationDtype', { locationDtype: location });
}

/** @type {typeof import('./dtype-utils.js').applyBufferLayout} */
export function applyBufferLayout(buffer, location, outputDtype = null) {
  // Layout tracking is carried by WeightBuffer. For raw GPUBuffer paths (norms),
  // we still tag runtime dtype so kernels can choose correct weight interpretation.
  const dtype = normalizeBufferDtype(location?.dtype ?? null, outputDtype);
  if (dtype) {
    tagBufferDtype(buffer, dtype);
  }
  return buffer;
}

const bf16ScratchU32 = new Uint32Array(1);
const bf16ScratchF32 = new Float32Array(bf16ScratchU32.buffer);

/** @type {typeof import('./dtype-utils.js').bf16ToF32} */
export function bf16ToF32(value) {
  bf16ScratchU32[0] = (value & 0xffff) << 16;
  return bf16ScratchF32[0];
}
