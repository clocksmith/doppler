import { readBuffer } from '../../../memory/buffer-pool.js';
import { f16ToF32Array } from '../../../inference/kv-cache/types.js';

/** @type {(value: any) => value is import('../../../gpu/tensor.js').Tensor} */
export function isTensorLike(value) {
  return !!value
    && typeof value === 'object'
    && Array.isArray(value.shape)
    && value.buffer != null;
}

/** @type {typeof import('./logits-rows.js').readLogitsRows} */
export async function readLogitsRows(logitsTensor, label) {
  if (!isTensorLike(logitsTensor) || logitsTensor.shape.length < 2) {
    throw new Error(`${label} requires logits tensor with shape [batch, dim].`);
  }
  const rows = Math.max(1, Math.floor(Number(logitsTensor.shape[0]) || 0));
  const cols = Math.max(1, Math.floor(Number(logitsTensor.shape[1]) || 0));
  const raw = await readBuffer(logitsTensor.buffer);
  const flat = logitsTensor.dtype === 'f16'
    ? f16ToF32Array(new Uint16Array(raw))
    : new Float32Array(raw);
  const requiredSize = rows * cols;
  if (flat.length < requiredSize) {
    throw new Error(
      `${label} logits readback underflow: expected ${requiredSize}, got ${flat.length}.`
    );
  }
  const slices = [];
  for (let row = 0; row < rows; row += 1) {
    const start = row * cols;
    const end = start + cols;
    slices.push(flat.subarray(start, end));
  }
  return { rows, cols, slices };
}
