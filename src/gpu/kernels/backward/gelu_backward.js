import { createElementwiseBackwardKernel } from './executor.js';

const { run, record } = createElementwiseBackwardKernel('gelu_backward');

export function runGeluBackward(input, gradOutput, options = {}) {
  return run(input, gradOutput, options);
}

export function recordGeluBackward(recorder, input, gradOutput, options = {}) {
  return record(recorder, input, gradOutput, options);
}
