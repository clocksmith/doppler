import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { loadShaderSource } from '../../src/gpu/kernels/shader-cache.js';
import { buildPackageSourceClosure, renderReferenceNpmIgnore } from '../../tools/package-source-closure.js';

const packageJson = JSON.parse(await fs.readFile(new URL('../../package.json', import.meta.url)));
const closure = await buildPackageSourceClosure(packageJson);
assert.deepEqual(closure.issues, []);
assert(closure.runtimeFiles.has('src/tooling/program-bundle-host.js'),
  'Forge reads its host module through a package-root file literal, not a module import');
assert(!closure.ignoredSourceFiles.has('tooling/program-bundle-host.js'));
assert(closure.ignoredReferenceFiles.has('channel-rotation.js'),
  'An unreferenced research oracle must stay outside the installed kernel suite');
assert.match(renderReferenceNpmIgnore(closure), /channel-rotation\.js/u);
const kernelDir = 'src/gpu/kernels/training/';
const kernelUrl = new URL('../../' + kernelDir, import.meta.url);
for (const name of (await fs.readdir(kernelUrl)).filter(file => /^tabgpt_.*\.wgsl$/u.test(file))) {
  const resource = kernelDir + name;
  assert(closure.packageResourceFiles.has(resource), `unpublished training shader: ${resource}`);
  assert.equal(await loadShaderSource(resource), await fs.readFile(new URL(name, kernelUrl), 'utf8'));
}
const resourcePolicy = JSON.parse(await fs.readFile(new URL('../../tools/policies/package-resource-policy.json', import.meta.url)));
const missingPublishedAncestor = structuredClone(resourcePolicy);
missingPublishedAncestor.runtimeResources = missingPublishedAncestor.runtimeResources.filter(file => !file.endsWith('/throughput.json'));
assert((await buildPackageSourceClosure(packageJson, missingPublishedAncestor)).issues
  .some(issue => issue.includes('extends an unpublished runtime profile: profiles/throughput')));
await assert.rejects(buildPackageSourceClosure(packageJson, {
  ...resourcePolicy, runtimeResources: [...resourcePolicy.runtimeResources, 'src/config/runtime/../../package.json'],
}), /Invalid published runtime resource/u);

// Publication exclusions cannot hide an imported asset or a profile ancestor.
const missingAncestor = structuredClone(packageJson);
missingAncestor.files.push('!src/config/runtime/profiles/throughput.json');
const brokenProfile = await buildPackageSourceClosure(missingAncestor);
assert(brokenProfile.issues.some((issue) => issue.includes('extends an unpublished runtime profile: profiles/throughput')));
const missingAsset = structuredClone(packageJson);
missingAsset.files.push('!src/config/kernels/registry.json');
const brokenRuntime = await buildPackageSourceClosure(missingAsset);
assert(brokenRuntime.issues.some((issue) => issue.includes('required runtime resource is excluded')));

// A path opened against the caller's working directory cannot be read from an installed package.
const workloadRegistry = 'src/experimental/training/workload-capsules/registry.json';
assert.deepEqual(resourcePolicy.workingDirectoryResources, [workloadRegistry]);
for (const entry of JSON.parse(await fs.readFile(workloadRegistry, 'utf8')).workloads) {
  assert(closure.ignoredSourceFiles.has(entry.path.slice('src/'.length)), `registry names a shipped workload: ${entry.path}`);
}
for (const [resource, message] of [
  ['src/config/kernels/registry.json', /not named only by package-root literals/u],
  ['src/config/evidence/source-intake-policy.json', /not named only by package-root literals/u],
  ['src/training.js', /Invalid working-directory resource/u],
]) {
  await assert.rejects(buildPackageSourceClosure(packageJson, {
    ...resourcePolicy, workingDirectoryResources: [resource],
  }), message);
}

// Test data that stays in the repository must exist, be read by a packaged module and not ship.
const [repositoryFixture] = resourcePolicy.repositoryResources;
assert(!closure.packageResourceFiles.has(repositoryFixture));
for (const [resource, message] of [
  ['tests/fixtures/no-such-fixture.json', /not a test fixture that a packaged module reads/u],
  ['src/config/kernels/registry.json', /not a test fixture that a packaged module reads/u],
]) {
  await assert.rejects(buildPackageSourceClosure(packageJson, { ...resourcePolicy, repositoryResources: [resource] }), message);
}
await assert.rejects(buildPackageSourceClosure({ ...packageJson, files: [...packageJson.files, repositoryFixture] }),
  /Repository resource is published/u);
assert((await buildPackageSourceClosure(packageJson, { ...resourcePolicy, repositoryResources: [] }))
  .packageResourceFiles.has(repositoryFixture));

// The archive npm would publish must hold exactly the closure resources.
const cache = await fs.mkdtemp(path.join(os.tmpdir(), 'doppler-closure-pack-'));
try {
  const result = spawnSync(process.platform === 'win32' ? 'npm.cmd' : 'npm',
    ['pack', '--dry-run', '--json', '--ignore-scripts', '--cache', cache],
    { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });
  assert.equal(result.status, 0, result.stderr);
  const packed = new Set(JSON.parse(result.stdout)[0].files.map((file) => file.path));
  assert(!packed.has(workloadRegistry), 'the repository workload registry must not be published');
  assert(packed.has('src/experimental/training/workloads.js'));
  for (const file of [...closure.runtimeFiles, ...closure.typeFiles, ...closure.packageResourceFiles]) {
    assert(packed.has(file), `archive is missing ${file}`);
  }
  for (const file of packed) {
    if (/\.(?:json|wgsl|html)$/u.test(file) && file !== 'package.json') {
      assert(closure.packageResourceFiles.has(file), `archive ships an unreachable resource: ${file}`);
    }
  }
} finally {
  await fs.rm(cache, { recursive: true, force: true });
}
console.log('package-source-closure.test: ok');
