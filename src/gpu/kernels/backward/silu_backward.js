import { createElementwiseBackwardKernel } from './executor.js';

const { run, record } = createElementwiseBackwardKernel('silu_backward');

/** @type {typeof import('./silu_backward.js').runSiluBackward} */
export function runSiluBackward(input, gradOutput, options = {}) {
  return run(input, gradOutput, options);
}

/** @type {typeof import('./silu_backward.js').recordSiluBackward} */
export function recordSiluBackward(recorder, input, gradOutput, options = {}) {
  return record(recorder, input, gradOutput, options);
}
