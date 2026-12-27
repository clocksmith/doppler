import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { mkdtemp, mkdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { blocksGpuPackages, resolveTestFiles } from '../../tools/lib/node-test-suites.js';

// Each suite either opens a GPU device or cannot: its processes cannot load the two packages that supply one.
const OPENS_A_DEVICE = ['unit-webgpu', 'unit-browser', 'gpu', 'all'];
const { suites } = JSON.parse(readFileSync(new URL('../../tools/policies/test-coverage-policy.json', import.meta.url), 'utf8'));
for (const suite of Object.keys(suites)) assert.equal(blocksGpuPackages(suite), !OPENS_A_DEVICE.includes(suite), suite);
// A suite that excludes unit-webgpu leaves its device tests to that suite.
assert.deepEqual(resolveTestFiles('tools-privacy').filter((file) => resolveTestFiles('unit-webgpu').includes(file)), []);
assert.deepEqual(resolveTestFiles('unit').filter((file) => resolveTestFiles('unit-webgpu').includes(file)), []);
assert.throws(() => blocksGpuPackages('x', { suites: { x: { gpuPackages: 'allowed' } } }), /must be "blocked" or absent/);

const root = await mkdtemp(join(tmpdir(), 'doppler-gpu-block-'));
try {
  const esm = join(root, 'esm');
  await mkdir(esm);
  await writeFile(join(esm, 'package.json'), '{"type":"module"}');
  const cases = {
    'imports.test.js': "await import('webgpu').then(() => console.log('gpu package loaded'), (error) => console.log(`load failed: ${error.code}`));",
    'subpath.test.js': "await import('doe-gpu/node-webgpu').then(() => console.log('gpu package loaded'), (error) => console.log(`load failed: ${error.code}`));",
    'requires.test.js': "import { createRequire } from 'node:module';\ntry { createRequire(import.meta.url)('webgpu'); console.log('gpu package loaded'); } catch (error) { console.log(`load failed: ${error.code}`); }",
    'spawns.test.js': "import { spawnSync } from 'node:child_process';\nconst child = spawnSync(process.execPath, ['-e', \"import('webgpu').then(() => console.log('gpu package loaded'), (error) => console.log('load failed: ' + error.code))\"], { encoding: 'utf8', cwd: import.meta.dirname });\nprocess.stdout.write(child.stdout + child.stderr);\nif (child.status !== 0) throw new Error('the child process failed');",
    'plain.test.js': "await import('node:fs');\nconsole.log('load failed: none attempted');",
  };
  // A caller's own block must not decide what an unblocked run does.
  const { DOPPLER_TEST_GPU_BLOCKED_SUITE: _suite, NODE_OPTIONS: _options, ...env } = process.env;
  for (const [name, source] of Object.entries(cases)) {
    const file = join(esm, name);
    await writeFile(file, source);
    const loads = name !== 'plain.test.js';
    const blocked = spawnSync(process.execPath, ['tools/run-node-tests.js', '--suite', 'unit', file], { encoding: 'utf8', timeout: 30000, env });
    assert.equal(blocked.status, loads ? 1 : 0, `${name}: ${blocked.stdout}${blocked.stderr}`);
    if (loads) {
      assert.match(blocked.stdout + blocked.stderr, /the "unit" suite runs without a GPU device, and this test loads "(?:webgpu|doe-gpu\/node-webgpu)"/, name);
      assert.match(blocked.stdout + blocked.stderr, /suites\["unit-webgpu"\]\.roots in tools\/policies\/test-coverage-policy\.json/, name);
      assert.doesNotMatch(blocked.stdout, /gpu package loaded|load failed/, `${name}: the load must not return to the test`);
    }
    // Named alone, the file belongs to no blocked suite. No package resolves from the temporary folder, so no device opens.
    const open = spawnSync(process.execPath, ['tools/run-node-tests.js', file], { encoding: 'utf8', timeout: 30000, env });
    assert.equal(open.status, 0, `${name}: ${open.stdout}${open.stderr}`);
    assert.match(open.stdout, loads ? /load failed: (?:ERR_MODULE_NOT_FOUND|MODULE_NOT_FOUND)/ : /load failed: none attempted/, name);
    assert.doesNotMatch(open.stdout + open.stderr, /runs without a GPU device/, name);
  }
} finally {
  await rm(root, { recursive: true, force: true });
}

console.log('unit-suite-gpu-block.test: ok');
