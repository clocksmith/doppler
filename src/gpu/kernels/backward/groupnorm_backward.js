import { createBackwardKernel } from './executor.js';

/** @type {import('./executor.js').BackwardKernelSpec<import('./groupnorm_backward.js').GroupNormBackwardOptions>} */
const spec = {
  uniformSize: 32,
  writeUniforms: (view, opts) => {
    view.setUint32(0, opts.channels, true);
    view.setUint32(4, opts.height, true);
    view.setUint32(8, opts.width, true);
    view.setUint32(12, opts.numGroups, true);
    view.setFloat32(16, opts.eps ?? 1e-5, true);
  },
  calcWorkgroups: (opts) => opts.numGroups,
  outputBytes: (opts) => opts.channels * opts.height * opts.width * 4,
  outputShape: (opts) => [opts.channels, opts.height, opts.width],
  getDevice: true,
  validate: (opts) => {
    if (!opts.channels || !opts.height || !opts.width || !opts.numGroups) {
      throw new Error('groupnorm backward requires all dimensions');
    }
  },
};
const { run, record } = createBackwardKernel('groupnorm_backward', spec);

/** @type {typeof import('./groupnorm_backward.js').runGroupNormBackward} */
export async function runGroupNormBackward(input, weight, gradOutput, options = /** @type {import('./groupnorm_backward.js').GroupNormBackwardOptions} */ ({})) {
  return run(input, weight, gradOutput, options);
}

/** @type {typeof import('./groupnorm_backward.js').recordGroupNormBackward} */
export async function recordGroupNormBackward(recorder, input, weight, gradOutput, options = /** @type {import('./groupnorm_backward.js').GroupNormBackwardOptions} */ ({})) {
  return record(recorder, input, weight, gradOutput, options);
}
