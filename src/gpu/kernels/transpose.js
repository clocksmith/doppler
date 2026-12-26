import { acquireBuffer, releaseBuffer } from '../../memory/buffer-pool.js';
import { createTensor, dtypeBytes } from '../tensor.js';
import { unifiedKernelWrapper } from './kernel-execution.js';
import { planStridedDispatch } from './kernel-geometry.js';

async function _transpose(target, input, rows, cols, options = {}) {
  const { outputBuffer = null } = options;
  const bytesPerElement = dtypeBytes(input.dtype);
  const outputSize = rows * cols * bytesPerElement;
  const outputBuf = outputBuffer || acquireBuffer(outputSize, undefined, 'transpose_output');
  const ownedOutput = outputBuffer ? null : outputBuf;
  const dispatchPlan = planStridedDispatch(target, cols);

  try {
    await unifiedKernelWrapper(
      'transpose',
      target,
      'default',
      [input, outputBuf],
      { rows, cols, dispatch_stride: dispatchPlan.dispatchStride, _pad1: 0 },
      [dispatchPlan.workgroups[0], rows, 1]
    );

    return createTensor(outputBuf, input.dtype, [cols, rows], 'transpose_output');
  } catch (error) {
    if (ownedOutput) {
      releaseBuffer(ownedOutput);
    }
    throw error;
  }
}

export async function runTranspose(input, rows, cols, options = {}) {
  return _transpose(null, input, rows, cols, options);
}

export async function recordTranspose(recorder, input, rows, cols, options = {}) {
  return _transpose(recorder, input, rows, cols, options);
}
