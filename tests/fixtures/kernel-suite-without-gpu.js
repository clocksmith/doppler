import { installNodeFileFetchShim } from '../../src/tooling/node-file-fetch.js';

// Runs a copy of the browser kernel suite with no GPU and returns one test's result: every
// test fails here, except one that is skipped before it asks for a device.
export async function kernelResultWithoutGpu(suiteUrl, name) {
  installNodeFileFetchShim();
  globalThis.window ??= { addEventListener() {} }; // The suite's page module registers itself there.
  const { runKernelSuite } = await import(suiteUrl);
  const { error, warn } = console;
  console.error = console.warn = () => {};
  try {
    const harness = new Proxy({}, { get() { throw new Error('no GPU in this check'); } });
    return (await runKernelSuite(harness)).find(result => result.name === name);
  } finally {
    Object.assign(console, { error, warn });
  }
}
