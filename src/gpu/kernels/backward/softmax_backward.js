import { createElementwiseBackwardKernel } from './executor.js';

const { run, record } = createElementwiseBackwardKernel('softmax_backward', {
  writeUniforms: (view, opts) => {
    view.setUint32(0, opts.rows, true);
    view.setUint32(4, opts.cols, true);
  },
  validate: (opts) => {
    if (!opts.rows || !opts.cols) throw new Error('softmax backward requires rows and cols');
  },
});

export function runSoftmaxBackward(input, gradOutput, options = {}) {
  return run(input, gradOutput, options);
}

export function recordSoftmaxBackward(recorder, input, gradOutput, options = {}) {
  return record(recorder, input, gradOutput, options);
}
