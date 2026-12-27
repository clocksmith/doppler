// tools/run-node-tests.js preloads this file into every process of a suite whose
// policy says `"gpuPackages": "blocked"`. A device reaches Node only through the
// optional `webgpu` or `doe-gpu` package, so refusing both keeps the suite off
// the GPU on every machine, as an install made with `--omit=optional` does.
import module from 'node:module';

export const GPU_PACKAGE = /^(?:webgpu|doe-gpu)(?:\/|$)/;

const suite = process.env.DOPPLER_TEST_GPU_BLOCKED_SUITE;
if (suite) {
  if (typeof module.registerHooks !== 'function') {
    throw new Error(`The "${suite}" suite needs Node 22.15 or newer: it uses module.registerHooks to keep the GPU packages out.`);
  }
  module.registerHooks({
    resolve(specifier, context, nextResolve) {
      if (GPU_PACKAGE.test(specifier)) {
        console.error(
          `[node-tests] the "${suite}" suite runs without a GPU device, and this test loads "${specifier}". `
          + 'List the test file under suites["unit-webgpu"].roots in tools/policies/test-coverage-policy.json.'
        );
        process.exit(1);
      }
      return nextResolve(specifier, context);
    },
  });
}
