// tools/run-node-tests.js preloads this file into every process of a suite whose
// policy says `"gpuPackages": "blocked"`. A test reaches a GPU device through the
// optional `webgpu` or `doe-gpu` package, or through a browser it starts, so
// refusing both keeps the suite off the GPU on every machine. It reaches the Node
// processes that inherit the test's environment.
import { ChildProcess } from 'node:child_process';
import { writeSync } from 'node:fs';
import module from 'node:module';
import { isMainThread } from 'node:worker_threads';

const suite = process.env.DOPPLER_TEST_GPU_BLOCKED_SUITE;
const GPU_PACKAGE = /^(?:webgpu|doe-gpu)(?:\/|$)/;
const GPU_PACKAGE_FILE = /\/node_modules\/(?:webgpu|doe-gpu)\//;

// Playwright and Puppeteer start a browser with one of these.
const BROWSER_ARGUMENT = /^--remote-debugging-(?:pipe|port)(?:=|$)/;

function refuse(action, owner) {
  const message = `[node-tests] the "${suite}" suite runs without a GPU device, and this test ${action}. `
    + `List the test file under suites["${owner}"].roots in tools/policies/test-coverage-policy.json.`;
  writeSync(2, `${message}\n`);
  // process.exit() in a worker thread ends that thread alone.
  if (isMainThread) process.exit(1);
  process.kill(process.pid);
  throw new Error(message);
}

if (suite) {
  if (typeof module.registerHooks !== 'function') {
    throw new Error(`The "${suite}" suite needs Node 22.15 or newer: it uses module.registerHooks to keep the GPU packages out.`);
  }
  module.registerHooks({
    resolve(specifier, context, nextResolve) {
      if (GPU_PACKAGE.test(specifier)) refuse(`loads "${specifier}"`, 'unit-webgpu');
      const resolved = nextResolve(specifier, context);
      // A load by file path names no package.
      if (GPU_PACKAGE_FILE.test(resolved?.url ?? '')) refuse(`loads "${specifier}"`, 'unit-webgpu');
      return resolved;
    },
  });
  const spawn = ChildProcess.prototype.spawn;
  ChildProcess.prototype.spawn = function spawnUnlessBrowser(options) {
    if (options?.args?.some((argument) => BROWSER_ARGUMENT.test(argument))) refuse(`starts a browser ("${options.file}")`, 'unit-browser');
    return spawn.call(this, options);
  };
}
