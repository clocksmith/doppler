import { createElementwiseBackwardKernel } from './executor.js';

const { run, record } = createElementwiseBackwardKernel('silu_backward');

export function runSiluBackward(input, gradOutput, options = {}) {
  return run(input, gradOutput, options);
}

export function recordSiluBackward(recorder, input, gradOutput, options = {}) {
  return record(recorder, input, gradOutput, options);
}
