import { createBackwardKernel } from './executor.js';

/** @type {import('./executor.js').BackwardKernelSpec<import('./bias_add_backward.js').BiasAddBackwardOptions>} */
const spec = {
  uniformSize: 16,
  writeUniforms: (view, opts) => {
    view.setUint32(0, opts.numTokens, true);
    view.setUint32(4, opts.dim, true);
  },
  calcWorkgroups: (opts) => Math.ceil(opts.dim / 256),
  outputBytes: (opts) => opts.dim * 4,
  outputShape: (opts) => [opts.dim],
  getDevice: true,
  validate: (opts) => {
    if (!opts.numTokens || !opts.dim) throw new Error('bias_add backward requires numTokens and dim');
  },
};
const { run, record } = createBackwardKernel('bias_add_backward', spec);

/** @type {typeof import('./bias_add_backward.js').runBiasAddBackward} */
export async function runBiasAddBackward(gradOutput, options = /** @type {import('./bias_add_backward.js').BiasAddBackwardOptions} */ ({})) {
  return run(gradOutput, options);
}

/** @type {typeof import('./bias_add_backward.js').recordBiasAddBackward} */
export async function recordBiasAddBackward(recorder, gradOutput, options = /** @type {import('./bias_add_backward.js').BiasAddBackwardOptions} */ ({})) {
  return record(recorder, gradOutput, options);
}
