import { createTensor, dtypeBytes } from '../tensor.js';
import { unifiedKernelWrapper, withKernelOutput } from './kernel-execution.js';
import { selectRuleValue } from './rule-registry.js';
import { planStridedDispatch } from './kernel-geometry.js';

function selectReluVariant(dtype) {
  return selectRuleValue('relu', 'variant', { dtype });
}

function resolveCount(input, countOverride) {
  if (Number.isFinite(countOverride) && countOverride > 0) {
    return Math.floor(countOverride);
  }
  if (Array.isArray(input.shape) && input.shape.length > 0) {
    return input.shape.reduce((acc, value) => acc * value, 1);
  }
  return Math.floor(input.buffer.size / dtypeBytes(input.dtype));
}

async function _relu(target, input, options = {}) {
  const { count = null, outputBuffer = null } = options;
  const size = resolveCount(input, count);
  const variant = selectReluVariant(input.dtype);
  const dispatchPlan = planStridedDispatch(target, size);

  options.signal?.throwIfAborted();
  return withKernelOutput(target, outputBuffer, size * dtypeBytes(input.dtype), 'relu_output', async (output) => {
    await unifiedKernelWrapper(
      'relu',
      target,
      variant,
      [input, output],
      { size, dispatch_stride: dispatchPlan.dispatchStride, _pad1: 0, _pad2: 0 },
      dispatchPlan.workgroups, null, null, null, options.signal
    );

    return createTensor(output, input.dtype, [...input.shape], 'relu_output');
  });
}

export async function runReLU(input, options = {}) {
  return _relu(null, input, options);
}

export async function recordReLU(recorder, input, options = {}) {
  return _relu(recorder, input, options);
}
