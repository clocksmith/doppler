import { createElementwiseBackwardKernel } from './executor.js';

/** @type {Pick<import('./executor.js').BackwardKernelSpec<import('./softmax_backward.js').SoftmaxBackwardOptions>, 'writeUniforms' | 'validate'>} */
const spec = {
  writeUniforms: (view, opts) => {
    view.setUint32(0, opts.rows, true);
    view.setUint32(4, opts.cols, true);
  },
  validate: (opts) => {
    if (!opts.rows || !opts.cols) throw new Error('softmax backward requires rows and cols');
  },
};
const { run, record } = createElementwiseBackwardKernel('softmax_backward', spec);

/** @type {typeof import('./softmax_backward.js').runSoftmaxBackward} */
export function runSoftmaxBackward(input, gradOutput, options = /** @type {import('./softmax_backward.js').SoftmaxBackwardOptions} */ ({})) {
  return run(input, gradOutput, options);
}

/** @type {typeof import('./softmax_backward.js').recordSoftmaxBackward} */
export function recordSoftmaxBackward(recorder, input, gradOutput, options = /** @type {import('./softmax_backward.js').SoftmaxBackwardOptions} */ ({})) {
  return record(recorder, input, gradOutput, options);
}
