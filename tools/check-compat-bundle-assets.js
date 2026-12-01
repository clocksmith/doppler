#!/usr/bin/env node
/**
 * Package check without a browser, GPU or model: install the exact `npm pack` tarball, bundle
 * `dopplerx/compat` with default esbuild and default Vite, and start a model load from each bundle
 * in a runtime without Node globals. Every JSON asset must come from the bundle, so the only
 * package files a load may request are shaders. The bundled revocation registry must still deny.
 *
 * Usage: node tools/check-compat-bundle-assets.js [--archive <tarball>]
 */
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';
import { build as viteBuild } from 'vite';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const ORIGIN = 'https://bundle.invalid';
const MODEL_ID = 'bundle-asset-fixture';

function run(command, args, cwd) {
  const result = spawnSync(command, args, { cwd, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });
  if (result.status !== 0) throw new Error(`${command} ${args.join(' ')} failed:\n${result.stderr || result.stdout}`);
  return result.stdout;
}

/** The package reads its own JSON only through literal imports, which bundlers can follow. */
function assertNoRuntimeJsonAssets(sourceFiles) {
  const offenders = sourceFiles.filter((file) => {
    const source = fs.readFileSync(file, 'utf8');
    return /loadJson\(\s*['"`]\.{1,2}\//u.test(source) || /new URL\(\s*['"`][^'"`]+\.json['"`]\s*,\s*import\.meta\.url/u.test(source);
  });
  assert.deepEqual(offenders, [], 'package JSON must be imported literally so bundlers include it');
}

// Runs inside a child process: hides Node, supplies a fake GPU, records every request and reports the outcome.
const PROBE = `
const limits = { maxStorageBufferBindingSize: 1 << 20, maxBufferSize: 1 << 20, maxComputeWorkgroupSizeX: 256,
  maxComputeWorkgroupSizeY: 1, maxComputeWorkgroupSizeZ: 1, maxComputeInvocationsPerWorkgroup: 256,
  maxComputeWorkgroupStorageSize: 16384, maxStorageBuffersPerShaderStage: 8, maxUniformBufferBindingSize: 65536 };
const report = { requests: [], deviceRequested: false, error: null, revocationId: null };
const device = { features: new Set(), limits, lost: new Promise(() => {}),
  queue: { submit() {}, writeBuffer() {}, onSubmittedWorkDone: async () => {} },
  createBuffer: ({ size, usage }) => ({ size, usage, destroy() {}, unmap() {}, mapAsync: async () => {} }),
  createBindGroup: value => value, createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }), createShaderModule: () => ({}),
  createCommandEncoder: () => ({ beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
    copyBufferToBuffer() {}, finish: () => ({}) }), destroy() {} };
const adapter = { features: new Set(), limits, info: { vendor: 'apple', architecture: 'metal-3', device: 'apple-m3', description: 'Apple M3 Pro' },
  requestDevice: async () => { report.deviceRequested = true; return device; } };
Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { gpu: { requestAdapter: async () => adapter } } });
globalThis.GPUBufferUsage = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128 };
globalThis.GPUMapMode = { READ: 1 };
globalThis.location = new URL(${JSON.stringify(`${ORIGIN}/`)});
globalThis.__DOPPLER_KERNEL_BASE_PATH__ = ${JSON.stringify(`${ORIGIN}/kernels`)};
globalThis.fetch = async input => { report.requests.push(String(input?.url ?? input)); return new Response('', { status: 404 }); };
const [bundle] = process.argv.slice(2), print = console.log;
for (const name of ['log', 'info', 'warn', 'error', 'debug']) console[name] = () => {};
const exit = process.exit.bind(process);
delete globalThis.process;
try {
  const { doppler } = await import(bundle);
  await doppler.load({ manifest: { modelId: ${JSON.stringify(MODEL_ID)} }, baseUrl: ${JSON.stringify(`${ORIGIN}/model`)} }, { cache: false });
} catch (error) { report.error = error.message; report.revocationId = error.revocationId ?? null; }
print(JSON.stringify(report));
exit(0);
`;

function startLoad(directory, bundle) {
  const probe = path.join(directory, 'probe.mjs');
  fs.writeFileSync(probe, PROBE);
  return JSON.parse(run(process.execPath, [probe, path.resolve(bundle)], directory).trim().split('\n').pop());
}

function assertLoadUsesOnlyBundledJson(name, report) {
  const assets = report.requests.filter((url) => !url.startsWith(`${ORIGIN}/model/`));
  assert.deepEqual(assets.filter((url) => !/^https:\/\/bundle\.invalid\/kernels\/.+\.wgsl$/u.test(url)), [],
    `${name}: a model load requested a package asset that is not a shader`);
  assert.equal(report.deviceRequested, true, `${name}: the load stopped before the GPU: ${report.error}`);
}

const revocationTargets = (modelIds) => ({ logicalModelIds: [], modelIds, sourceCheckpointIds: [], weightCapsuleIds: [],
  manifestVariantIds: [], artifactVariantIds: [], adapterIds: [], adapterDigests: [] });

/** A registry that revokes the fixture, in the place of the packaged one. */
const revokingRegistry = {
  name: 'revoking-registry',
  setup(build) {
    build.onLoad({ filter: /revocation-registry\.json$/ }, ({ path: file }) => {
      const registry = JSON.parse(fs.readFileSync(file, 'utf8'));
      registry.revocations = [{
        id: 'bundle-asset-check', state: 'revoked', issuedAtUtc: registry.updatedAtUtc, severity: 'correctness',
        reason: 'Bundle asset check.', evidencePaths: ['tools/check-compat-bundle-assets.js'],
        targets: revocationTargets([MODEL_ID]), replacements: revocationTargets([]),
      }];
      return { contents: JSON.stringify(registry), loader: 'json' };
    });
  },
};

async function main() {
  const flag = process.argv.indexOf('--archive');
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'doppler-bundle-assets-'));
  try {
    const archive = flag === -1
      ? path.join(temp, run('npm', ['pack', '--silent', '--ignore-scripts', '--pack-destination', temp], ROOT_DIR).trim().split('\n').pop())
      : path.resolve(process.argv[flag + 1]);
    const consumer = path.join(temp, 'consumer');
    fs.mkdirSync(consumer);
    fs.writeFileSync(path.join(consumer, 'package.json'), '{"private":true,"type":"module"}\n');
    run('npm', ['install', archive, '--ignore-scripts', '--omit=optional', '--no-audit', '--no-fund'], consumer);
    const entry = path.join(consumer, 'entry.mjs');
    fs.writeFileSync(entry, "export { doppler } from 'dopplerx/compat';\n");
    const bundle = (outfile, plugins = []) => esbuild.build({ entryPoints: [entry], bundle: true, format: 'esm', platform: 'browser',
      outfile, plugins, metafile: true, logLevel: 'silent', absWorkingDir: consumer });

    const esbuildOut = path.join(temp, 'esbuild/bundle.mjs');
    const { metafile } = await bundle(esbuildOut);
    const inputs = Object.keys(metafile.inputs).map((file) => path.resolve(consumer, file));
    assertNoRuntimeJsonAssets(inputs.filter((file) => file.endsWith('.js')));
    assertLoadUsesOnlyBundledJson('esbuild', startLoad(temp, esbuildOut));

    await viteBuild({ root: consumer, configFile: false, publicDir: false, logLevel: 'silent', build: { outDir: path.join(temp, 'vite'),
      emptyOutDir: false, minify: false, lib: { entry, formats: ['es'], fileName: () => 'bundle.js' } } });
    fs.writeFileSync(path.join(temp, 'vite/package.json'), '{"type":"module"}\n');
    assertLoadUsesOnlyBundledJson('vite', startLoad(temp, path.join(temp, 'vite/bundle.js')));

    const revokedOut = path.join(temp, 'revoked/bundle.mjs');
    await bundle(revokedOut, [revokingRegistry]);
    const revoked = startLoad(temp, revokedOut);
    assert.equal(revoked.revocationId, 'bundle-asset-check', `the bundled revocation registry did not deny the model: ${revoked.error}`);
    assert.equal(revoked.deviceRequested, false, 'a revoked model must be denied before the GPU');

    const { version } = JSON.parse(fs.readFileSync(path.join(consumer, 'node_modules/dopplerx/package.json'), 'utf8'));
    console.log(`[bundle-assets] dopplerx ${version}: esbuild and Vite bundles carry ${inputs.filter((file) => file.endsWith('.json')).length} JSON assets and enforce revocation`);
  } finally {
    fs.rmSync(temp, { recursive: true, force: true });
  }
}

await main();
