import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { mkdtemp, mkdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, relative } from 'node:path';
import { blocksGpuPackages, resolveTestFiles } from '../../tools/lib/node-test-suites.js';

// Each suite either may open a GPU device or cannot load the packages that supply one.
const OPENS_A_DEVICE = ['unit-webgpu', 'unit-browser', 'gpu', 'all'];
const { suites } = JSON.parse(readFileSync(new URL('../../tools/policies/test-coverage-policy.json', import.meta.url), 'utf8'));
for (const suite of Object.keys(suites)) assert.equal(blocksGpuPackages(suite), !OPENS_A_DEVICE.includes(suite), suite);
assert.throws(() => blocksGpuPackages('x', { suites: { x: { gpuPackages: 'allowed' } } }), /must be "blocked" or absent/);

// A device test that waits for a model folder or a variable loads nothing until then, so the
// block cannot see it. Its imports can: these belong to unit-webgpu or, with Playwright, to
// unit-browser.
const SELF = 'tests/tooling/unit-suite-gpu-block.test.js';
// These two give bootstrapNodeWebGPU stand-in providers and load no GPU package.
const PROVIDER_TESTS = ['tests/integration/node-provider-standalone.test.js', 'tests/integration/node-webgpu-bootstrap.test.js'];
const DEVICE_IMPORT = /helpers\/gpu-probe\.js'|(?:from\s+|import\(\s*|require\(\s*)'(?:webgpu|doe-gpu|playwright)(?:\/[^']*)?'/;
for (const suite of Object.keys(suites).filter((name) => blocksGpuPackages(name))) {
  for (const file of resolveTestFiles(suite)) {
    const name = relative(process.cwd(), file).split('\\').join('/');
    if (name === SELF) continue;
    const source = readFileSync(file, 'utf8');
    assert.doesNotMatch(source, DEVICE_IMPORT, `${name} is in "${suite}" and imports a way to a GPU device`);
    if (!PROVIDER_TESTS.includes(name)) {
      assert.doesNotMatch(source, /bootstrapNodeWebGPU/, `${name} is in "${suite}" and opens the Node WebGPU provider`);
    }
  }
}

const root = await mkdtemp(join(tmpdir(), 'doppler-gpu-block-'));
try {
  const esm = join(root, 'esm');
  // Stand-ins: the real packages are optional, and loading one here must open nothing.
  await mkdir(join(esm, 'node_modules', 'webgpu'), { recursive: true });
  await writeFile(join(esm, 'node_modules', 'webgpu', 'package.json'), '{"name":"webgpu","type":"module","main":"index.js"}');
  await writeFile(join(esm, 'node_modules', 'webgpu', 'index.js'), "console.log('gpu package loaded');");
  await writeFile(join(esm, 'package.json'), '{"type":"module"}');
  await writeFile(join(esm, 'worker.js'), "await import('webgpu');");
  const report = "then(() => {}, (error) => console.log(`load failed: ${error.code}`));";
  const cases = {
    'imports.test.js': [true, `await import('webgpu').${report}`],
    'subpath.test.js': [true, `await import('doe-gpu/node-webgpu').${report}`],
    'requires.test.js': [true, "import { createRequire } from 'node:module';\ncreateRequire(import.meta.url)('webgpu');"],
    'by-path.test.js': [true, "await import('./node_modules/webgpu/index.js');"],
    'resolved.test.js': [true, "import { createRequire } from 'node:module';\nconst require = createRequire(import.meta.url);\nawait import(require.resolve('webgpu'));"],
    'spawns.test.js': [true, "import { spawnSync } from 'node:child_process';\nconst child = spawnSync(process.execPath, ['-e', \"import('webgpu')\"], { encoding: 'utf8', cwd: import.meta.dirname });\nprocess.stdout.write(child.stdout + child.stderr);\nif (child.status !== 0) throw new Error('the child process failed');"],
    'worker.test.js': [true, "import { Worker } from 'node:worker_threads';\nawait new Promise((resolve) => new Worker(new URL('./worker.js', import.meta.url)).on('exit', resolve));"],
    'browser.test.js': ['unit-browser', "import { spawn } from 'node:child_process';\nconst child = spawn(process.execPath, ['-e', \"console.log('browser stand-in started')\", '--', '--remote-debugging-pipe'], { stdio: 'inherit' });\nawait new Promise((resolve) => child.on('exit', resolve));"],
    'plain.test.js': [false, "await import('node:fs');\nconsole.log('none attempted');"],
  };
  // A caller's own block, or its module path, must not decide what an unblocked run does.
  const { DOPPLER_TEST_GPU_BLOCKED_SUITE: _suite, NODE_OPTIONS: _options, NODE_PATH: _path, DOPPLER_NODE_WEBGPU_MODULE: _module, ...env } = process.env;
  const run = (args, environment = env) => spawnSync(process.execPath, ['tools/run-node-tests.js', ...args], { encoding: 'utf8', timeout: 30000, env: environment });
  for (const [name, [loads, source]] of Object.entries(cases)) {
    const file = join(esm, name);
    await writeFile(file, source);
    const blocked = run(['--suite', 'unit', file]);
    const output = blocked.stdout + blocked.stderr;
    assert.equal(blocked.status, loads ? 1 : 0, `${name}: ${output}`);
    if (loads) {
      assert.match(output, /the "unit" suite runs without a GPU device, and this test (?:loads "[^"]+"|starts a browser \("[^"]+"\))/, name);
      assert.ok(output.includes(`suites["${loads === true ? 'unit-webgpu' : loads}"].roots in tools/policies/test-coverage-policy.json`), `${name}: ${output}`);
      assert.doesNotMatch(output, /package loaded|load failed|stand-in started/, `${name}: the load must not return to the test`);
    }
    // Named alone, the file belongs to no blocked suite.
    const open = run([file]);
    assert.equal(open.status, 0, `${name}: ${open.stdout}${open.stderr}`);
    assert.match(open.stdout, loads ? /gpu package loaded|load failed: ERR_MODULE_NOT_FOUND|stand-in started/ : /none attempted/, name);
    assert.doesNotMatch(open.stdout + open.stderr, /runs without a GPU device/, name);
  }
  // A provider named in the environment would bring its own device.
  const provided = run(['--suite', 'unit', join(esm, 'plain.test.js')], { ...env, DOPPLER_NODE_WEBGPU_MODULE: 'some-provider' });
  assert.equal(provided.status, 1);
  assert.match(provided.stderr, /DOPPLER_NODE_WEBGPU_MODULE names a provider\. Unset it, or run --suite unit-webgpu\./);
} finally {
  await rm(root, { recursive: true, force: true });
}

console.log('unit-suite-gpu-block.test: ok');
