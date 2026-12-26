import { readBuffer } from '../../memory/buffer-pool.js';
import { f16ToF32Array } from '../../inference/kv-cache/types.js';
import { finiteNumberOr } from '../../formats/require-value.js';

// Ignores values that are not finite.
/** @type {typeof import('./logits-math.js').argmax} */
export function argmax(values) {
  let bestIndex = 0;
  let bestValue = Number.NEGATIVE_INFINITY;
  for (let index = 0; index < values.length; index += 1) {
    if (Number.isFinite(values[index]) && values[index] > bestValue) {
      bestValue = values[index];
      bestIndex = index;
    }
  }
  return bestIndex;
}

/** @type {typeof import('./logits-math.js').softmax} */
export function softmax(values, temperature = 1) {
  const t = Math.max(1e-4, finiteNumberOr(temperature, 1));
  let max = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < values.length; i += 1) {
    const candidate = values[i] / t;
    if (candidate > max) max = candidate;
  }
  const exps = new Float32Array(values.length);
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) {
    const value = Math.exp((values[i] / t) - max);
    exps[i] = value;
    sum += value;
  }
  if (!Number.isFinite(sum) || sum <= 0) {
    const uniform = 1 / Math.max(1, values.length);
    exps.fill(uniform);
    return exps;
  }
  for (let i = 0; i < exps.length; i += 1) {
    exps[i] /= sum;
  }
  return exps;
}

/** @type {(value: any) => value is import('../../gpu/tensor.js').Tensor} */
export function isTensorLike(value) {
  return !!value
    && typeof value === 'object'
    && Array.isArray(value.shape)
    && value.buffer != null;
}

/** @type {typeof import('./logits-math.js').readLogitsRows} */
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
