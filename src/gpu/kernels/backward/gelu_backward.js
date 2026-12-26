import { createElementwiseBackwardKernel } from './executor.js';

const { run, record } = createElementwiseBackwardKernel('gelu_backward');

/** @type {typeof import('./gelu_backward.js').runGeluBackward} */
export function runGeluBackward(input, gradOutput, options = {}) {
  return run(input, gradOutput, options);
}

/** @type {typeof import('./gelu_backward.js').recordGeluBackward} */
export function recordGeluBackward(recorder, input, gradOutput, options = {}) {
  return record(recorder, input, gradOutput, options);
}
