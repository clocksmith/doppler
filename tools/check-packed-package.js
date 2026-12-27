#!/usr/bin/env node

import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createSignedCapsuleFixture, TEST_CAPSULE_AUTHORITY, TEST_CAPSULE_PUBLIC_KEY } from '../tests/helpers/capsule-v2-fixture.js';
import { createInstalledTokenSelectionFixture } from '../tests/helpers/installed-token-selection-fixture.js';
import { buildRuntimeClosure } from './check-capsule-runtime-closure.js';
import { createInstalledAdapterFixture } from '../tests/helpers/installed-adapter-fixture.js';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const commandLog = [];

function run(command, args, options = {}) {
  const result = spawnSync(command, args, {
    cwd: options.cwd ?? ROOT_DIR,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
  });
  commandLog.push({ command, args, cwd: options.cwd ?? ROOT_DIR, status: result.status,
    signal: result.signal, stdout: result.stdout, stderr: result.stderr, error: result.error?.message ?? null });
  if (result.status !== 0) {
    throw new Error(
      `${command} ${args.join(' ')} failed:\n${result.stderr || result.stdout || `exit code ${result.status ?? 1}`}`
    );
  }
  return result.stdout;
}

function collectExportSpecifiers(packageJson) {
  return Object.keys(packageJson.exports ?? {}).map((key) => (
    key === '.' ? packageJson.name : `${packageJson.name}${key.slice(1)}`
  ));
}

async function writeImportSmoke(consumerDir, packageJson) {
  const specifiers = collectExportSpecifiers(packageJson);
  const browserToolingPath = pathToFileURL(
    path.join(consumerDir, 'node_modules', packageJson.name, 'src/tooling-exports.browser.js')
  ).href;
  const source = [
    "import assert from 'node:assert/strict';",
    "assert.equal(Object.hasOwn(globalThis, 'DOPPLER'), false);",
    `const specifiers = ${JSON.stringify(specifiers)};`,
    'for (const specifier of specifiers) {',
    '  await import(specifier);',
    '}',
    `const runtime = await import('${packageJson.name}');`,
    `const legacy = await import('${packageJson.name}/runtime');`,
    "assert.equal(legacy, runtime);",
    "assert.equal(runtime.createDopplerRun, legacy.createDopplerRuntime);",
    "assert.equal(runtime.RUN_CORE_VERSION, legacy.RUNTIME_CORE_VERSION);",
    "assert.throws(() => runtime.createDopplerRun({}), /device port/);",
    "assert.equal(typeof runtime.openCapsule, 'function');",
    "assert.equal('openPack' in runtime, false);",
    "assert.equal('createFetchPackArtifactStore' in runtime, false);",
    `for (const removed of ['pack', 'run', 'capsule', 'electron', 'choice-scoring-contract', 'loaders', 'serve', 'tooling-experimental', 'orchestration', 'diffusion', 'energy', 'models/qwen3']) await assert.rejects(import('${packageJson.name}/' + removed), { code: 'ERR_PACKAGE_PATH_NOT_EXPORTED' });`,
    `await import(${JSON.stringify(browserToolingPath)});`,
    "assert.equal(Object.hasOwn(globalThis, 'DOPPLER'), false, 'package imports must not install diagnostics');",
    `const { createRuleRegistry, createKernelRegistry } = await import('${packageJson.name}/tooling/runtime');`,
    "const extension = value => ({ extensions: [{ domain: 'installed', group: 'test', rules: { choice: [{ match: {}, value }] } }] });",
    "const ra = createRuleRegistry(extension('a')), rb = createRuleRegistry(extension('b'));",
    "assert.equal(ra.selectRuleValue('installed', 'test', 'choice', {}), 'a');",
    "assert.equal(rb.selectRuleValue('installed', 'test', 'choice', {}), 'b');",
    "const ka = createKernelRegistry(), kb = createKernelRegistry();",
    "assert.notEqual(ka, kb);",
    "assert.throws(() => { ka.getKernelConfig('gelu', 'gelu').bindings[0].index = 7; }, TypeError);",
    "assert.equal(kb.getKernelConfig('gelu', 'gelu').bindings[0].index, 0);",
    "const calls = [];",
    "const va = createKernelRegistry({ validators: { gelu: { gelu: { id: 'installed.a/v1', validate: ({ uniforms }) => { calls.push('a:' + uniforms.size); throw new Error('installed A rejects'); } } } } });",
    "const vb = createKernelRegistry({ validators: { gelu: { gelu: { id: 'installed.b/v1', validate: ({ uniforms }) => { calls.push('b:' + uniforms.size); throw new Error('installed B rejects'); } } } } });",
    "const validationContext = { operation: 'gelu', variant: 'gelu', bindings: [], uniforms: { size: 8 }, workgroups: 1, constants: null, extraBindings: null };",
    "assert.throws(() => va.getKernelValidator('gelu', 'gelu')(validationContext), /installed A rejects/);",
    "assert.throws(() => vb.getKernelValidator('gelu', 'gelu')(validationContext), /installed B rejects/);",
    "assert.deepEqual(calls, ['a:8', 'b:8']);",
    `const { installDebugGlobal } = await import('${packageJson.name}/tooling');`,
    `const compat = await import('${packageJson.name}/compat');`,
    "const quickstartModels = await compat.doppler.listModels();",
    "assert.ok(Array.isArray(quickstartModels) && quickstartModels.length > 0, 'installed ./compat quickstart registry must resolve');",
    "const target = { DOPPLER: { retained: true } }; const previous = target.DOPPLER;",
    "const uninstall = installDebugGlobal(target); assert.equal(typeof target.DOPPLER.log.info, 'function');",
    "uninstall(); assert.equal(target.DOPPLER, previous);",
    "assert.equal(Object.hasOwn(globalThis, 'DOPPLER'), false);",
    `console.log(\`package import smoke passed (${specifiers.length} exports + browser condition)\`);`,
    '',
  ].join('\n');
  const smokePath = path.join(consumerDir, 'import-smoke.js');
  await fs.writeFile(smokePath, source, 'utf8');
  run(process.execPath, [smokePath], { cwd: consumerDir });
  console.log(`package import smoke passed (${specifiers.length} exports + browser condition)`);
}

async function runTrainingApiSmoke(consumerDir, packageJson) {
  const source = [
    `import { getTrainingCapabilities, TRAINING_BACKENDS } from '${packageJson.name}/training';`,
    // The legacy taskType spelling text_generation is still read (0.x compatibility rule).
    "const capabilities = getTrainingCapabilities({ kind: 'lora', baseModelId: 'qwen-3-5-0-8b-q4k-ehaf16', pipeline: { datasetFormat: 'text-pairs', taskType: 'text_generation' } });",
    "if (!capabilities.supported || capabilities.backends.webgpuNative.supported || !capabilities.backends.external.supported) throw new Error('training capability contract mismatch');",
    "if (TRAINING_BACKENDS.join(',') !== 'webgpu-native,external') throw new Error('training backend registry mismatch');",
    "console.log('package training API smoke passed');",
    '',
  ].join('\n');
  const smokePath = path.join(consumerDir, 'training-smoke.js');
  await fs.writeFile(smokePath, source, 'utf8');
  run(process.execPath, [smokePath], { cwd: consumerDir });
  console.log('package training API smoke passed');
}

async function writeTypeSmoke(consumerDir, packageJson) {
  const specifiers = collectExportSpecifiers(packageJson);
  const source = specifiers
    .map((specifier, index) => `type PackageExport${index} = typeof import(${JSON.stringify(specifier)});`)
    .join('\n') + `
// @ts-expect-error internal partition helpers must not leak through the minimal runtime
import { createLayerPartitionPlan } from '${packageJson.name}';
// @ts-expect-error runtime alias must expose the same declared minimal contract
import { serializeActivationFrame } from '${packageJson.name}/runtime';
import { createDopplerRun, RUN_CORE_VERSION, resolveEmbeddingBatchSemantics } from '${packageJson.name}';
import type { RunPorts, DopplerRun, DopplerRunSession, EmbeddingBatchSemantics } from '${packageJson.name}';
declare const embeddingManifest: Record<string, unknown>;
const embeddingBatchSemantics: EmbeddingBatchSemantics = resolveEmbeddingBatchSemantics(embeddingManifest);
// @ts-expect-error Embedding semantics cannot authorize generation subdivision.
embeddingBatchSemantics.operation.name = 'generate';
import type { ResidentPartitionSession, ResidentPartitionDescriptor, ResidentPartitionARequest,
  ResidentPartitionAResult, ResidentPartitionBRequest, ResidentPartitionBResult,
  ResidentPartitionTokenizationRequest, ResidentPartitionTokenizationResult,
  ResidentPartitionMetrics, PartitionTiming, ResidentRecoveryCapabilities } from '${packageJson.name}/partitions';
declare const resident: ResidentPartitionSession;
declare const aRequest: ResidentPartitionARequest;
declare const bRequest: ResidentPartitionBRequest;
declare const tokenizationRequest: ResidentPartitionTokenizationRequest;
const descriptor: ResidentPartitionDescriptor = resident.getDescriptor();
const generationDigest: string = descriptor.generationDigest;
const recovery: ResidentRecoveryCapabilities = resident.getRecoveryCapabilities();
// @ts-expect-error Capability reports cannot be changed to enable recovery.
recovery.checkpointImport = true;
// @ts-expect-error Readiness requires runtime admission, not a type assertion.
const assumedReady: true = descriptor.ready;
const aResult: Promise<ResidentPartitionAResult> = resident.executeGroup0(aRequest);
const bResult: Promise<ResidentPartitionBResult> = resident.executeGroup1(bRequest);
const tokenization: Promise<ResidentPartitionTokenizationResult> = resident.tokenize(tokenizationRequest);
bResult.then(result => { const metrics: ResidentPartitionMetrics = result.metrics;
  const timing: PartitionTiming = metrics; return timing; });
import type { DopplerGenerationResult, DopplerScopedModelSession } from '${packageJson.name}/compat';
import type { GenerationCompletion } from '${packageJson.name}/generation-contract';
declare const scopedSession: DopplerScopedModelSession;
scopedSession.generate('prompt').then((result: DopplerGenerationResult) => {
  const completion: GenerationCompletion | null = result.completion; return completion;
});
async function readScopedCompletion() {
  for await (const event of scopedSession.stream('prompt')) {
    if (event.type === 'complete') {
      const completion: GenerationCompletion | null = event.completion; return completion;
    }
  }
}
import { createKernelRegistry, createRuleRegistry } from '${packageJson.name}/tooling/runtime';
const mutableRequires: Array<'shader-f16' | 'subgroups'> = [];
const mutableWorkgroup: [number, number, number] = [256, 1, 1];
const kernels = createKernelRegistry({ extensions: { gelu: { variants: {
  consumer: { wgsl: 'gelu.wgsl', entryPoint: 'main', workgroup: mutableWorkgroup, requires: mutableRequires },
} } } });
mutableRequires.push('shader-f16');
mutableWorkgroup[0] = 128;
const config = kernels.getKernelConfig('gelu', 'consumer');
// @ts-expect-error Resolved kernel properties are frozen.
config.shaderFile = 'replacement.wgsl';
// @ts-expect-error Resolved workgroup tuples are frozen.
config.workgroupSize[0] = 1;
// @ts-expect-error Resolved requirements are frozen.
config.requires.push('probe');
// @ts-expect-error Resolved binding entries are frozen.
config.bindings[0].index = 99;
// @ts-expect-error Registry maps are frozen.
kernels.configs.gelu = {};
if (config.uniforms) {
  // @ts-expect-error Nested resolved uniform fields are frozen.
  config.uniforms.fields[0].offset = 99;
}
const mutableRules = [{ match: {}, value: { nested: ['a'] } }];
const rules = createRuleRegistry({ extensions: [{ domain: 'consumer', group: 'test', rules: { choice: mutableRules } }] });
mutableRules[0].value.nested.push('b');
const resolvedRules = rules.getRuleSet('consumer', 'test', 'choice');
// @ts-expect-error Resolved rule arrays are frozen.
resolvedRules.push(mutableRules[0]);
// @ts-expect-error Resolved rule entries are frozen.
resolvedRules[0].match = {};
// @ts-expect-error Nested resolved rule matches are frozen.
resolvedRules[0].match.feature = 'changed';
// @ts-expect-error Rule registry maps are frozen.
rules.ruleSets.consumer.test = {};
declare const runPorts: RunPorts;
const run: DopplerRun = createDopplerRun(runPorts);
const coreVersion: string = RUN_CORE_VERSION;
const runSession: Promise<DopplerRunSession> = run.openCapsule('model');
const legacyRunSession: Promise<DopplerRuntimeSession> = runSession;
import { createDocumentSearchRenderer, createDocumentSearchHostRenderer } from './renderer.js';
import { openCapsule } from '${packageJson.name}/host';
import type { DopplerCapsuleOpenOptions } from '${packageJson.name}/host';
import type { CapsuleRetainedLocalUse, CapsuleReleasePolicy } from '${packageJson.name}/host';
declare const retainedDecision: CapsuleRetainedLocalUse;
declare const releasePolicy: CapsuleReleasePolicy;
const retainedHostSession = openCapsule('/retained/capsule.json', {
  ...trustOptions, releasePolicy: { ...releasePolicy, retainedLocalUse: retainedDecision },
});
retainedHostSession.then(value => value.verification.lifecycle?.authorization.mode);
import { registerDocumentSearchReleaseMain } from './main.js';
import { createDocumentSearchReleaseStore, createDocumentSearchCheckpointStore, prepareDocumentSearchReleaseOptions } from './release-storage.js';
import type { RuntimePorts, CapsuleRerankRequest, CapsuleEmbeddingRequest, CapsuleEmbeddingResult, DopplerRuntimeSession } from '${packageJson.name}';
import type { ElectronReleaseStateCoordinator } from '${packageJson.name}/host/electron';
declare const ports: RuntimePorts;
declare const releaseState: ElectronReleaseStateCoordinator;
declare const request: CapsuleRerankRequest;
declare const trustOptions: DopplerCapsuleOpenOptions;
const hostRenderer = createDocumentSearchHostRenderer(releaseState, trustOptions);
hostRenderer.rerank(request).then(receipt => receipt.capsule.semanticRoot);
const hostSession: Promise<DopplerRuntimeSession> = openCapsule('https://application.example/capsule.json', trustOptions);
const renderer = createDocumentSearchRenderer(releaseState, ports);
renderer.rerank(request).then(receipt => receipt.capsule.semanticRoot);
const session: Promise<DopplerRuntimeSession> = renderer.openCurrent();
declare const embeddingRequest: CapsuleEmbeddingRequest;
const embedding: Promise<CapsuleEmbeddingResult> = session.then(value => value.embed(embeddingRequest));
session.then(value => {
  // @ts-expect-error Capsule embedding requires an application-bound request.
  value.embed('document');
  // @ts-expect-error Pooling overrides cannot change signed semantics.
  value.embed({ ...embeddingRequest, options: { embeddingMode: 'mean' } });
});
// @ts-expect-error Positional reranking cannot omit the application binding.
renderer.rerank('query', ['document']);
// @ts-expect-error Host ports must be explicit.
createDocumentSearchRenderer(releaseState);
type MainOptions = Parameters<typeof registerDocumentSearchReleaseMain>[0];
const stateStore: MainOptions['stateStore'] = createDocumentSearchReleaseStore('/private/application/releases.json');
const checkpointStore = createDocumentSearchCheckpointStore('/private/application/checkpoint.json');
declare const releaseOptions: Parameters<typeof prepareDocumentSearchReleaseOptions>[0];
prepareDocumentSearchReleaseOptions({ ...releaseOptions, checkpointStore }).then(options => {
  openCapsule('https://application.example/capsule.json', { ...trustOptions, ...options });
});
`;
  await fs.writeFile(path.join(consumerDir, 'consumer.ts'), source, 'utf8');
  await fs.writeFile(
    path.join(consumerDir, 'tsconfig.json'),
    `${JSON.stringify({
      compilerOptions: {
        module: 'NodeNext',
        moduleResolution: 'NodeNext',
        target: 'ES2022',
        lib: ['ES2022', 'DOM'],
        strict: true,
        noEmit: true,
        skipLibCheck: false,
      },
      include: ['consumer.ts'],
    }, null, 2)}\n`,
    'utf8'
  );
  const tscPath = path.join(ROOT_DIR, 'node_modules/typescript/bin/tsc');
  run(process.execPath, [tscPath, '-p', 'tsconfig.json'], { cwd: consumerDir });
  console.log(`package type smoke passed (${specifiers.length} public export declarations)`);
}

async function stageConsumerFile(source, target, packageName) {
  const content = await fs.readFile(source, 'utf8');
  const installedContent = content.replaceAll('dopplerx', packageName);
  await fs.writeFile(target, installedContent);
}

async function runElectronCapsuleSmoke(consumerDir, packageName) {
  const applicationFiles = {};
  for (const name of ['main', 'preload', 'renderer', 'release-storage']) {
    for (const extension of ['js', 'd.ts']) {
      const filename = `${name}.${extension}`;
      await stageConsumerFile(path.join(ROOT_DIR, 'examples/electron-document-search', filename), path.join(consumerDir, filename), packageName);
      const bytes = await fs.readFile(path.join(consumerDir, filename));
      applicationFiles[filename] = { sha256: createHash('sha256').update(bytes).digest('hex'), sizeBytes: bytes.length };
    }
  }
  await stageConsumerFile(path.join(ROOT_DIR, 'tests/helpers/electron-capsule-contract.js'), path.join(consumerDir, 'electron-capsule-contract.js'), packageName);
  await stageConsumerFile(path.join(ROOT_DIR, 'tests/fixtures/packed-electron-consumer.js'), path.join(consumerDir, 'electron-smoke.js'), packageName);
  const fixture = await createSignedCapsuleFixture({ operation: 'rerank' });
  await fs.writeFile(path.join(consumerDir, 'capsule-fixture.json'), JSON.stringify({
    capsule: fixture.capsule,
    trustedSigners: { [TEST_CAPSULE_AUTHORITY]: TEST_CAPSULE_PUBLIC_KEY },
    artifacts: [...fixture.artifactBytes].map(([id, bytes]) => [id, [...bytes]]),
  }));
  const output = run(process.execPath, ['electron-smoke.js'], { cwd: consumerDir });
  process.stdout.write(output);
  return applicationFiles;
}

async function assertInstalledFiles(consumerDir, packageJson) {
  const packageDir = path.join(consumerDir, 'node_modules', packageJson.name);
  const required = [
    'models/catalog.json',
    'src/tooling/command-runner.html',
    'tests/kernels/browser/kernel-suite.js',
    'tests/kernels/browser/test-page.js',
  ];
  for (const relativePath of required) {
    await fs.access(path.join(packageDir, relativePath));
  }
  const fixture = path.join(ROOT_DIR, 'tests/fixtures/kernel-suite-without-gpu.js');
  const suite = path.join(packageDir, 'tests/kernels/browser/kernel-suite.js');
  const skipped = run(process.execPath, ['--input-type=module', '--eval',
    `const { kernelResultWithoutGpu } = await import(${JSON.stringify(pathToFileURL(fixture).href)});
     const result = await kernelResultWithoutGpu(${JSON.stringify(pathToFileURL(suite).href)},
       'linear_attention_captured_prefill_and_continuation_accuracy');
     console.log(result.skipped === true && result.reason);`], { cwd: consumerDir });
  if (!skipped.includes('run this test from the Doppler repository')) {
    throw new Error(`installed kernel suite must skip the test whose data it lacks: ${skipped}`);
  }
  for (const optionalName of Object.keys(packageJson.optionalDependencies ?? {})) {
    try {
      await fs.access(path.join(consumerDir, 'node_modules', optionalName));
    } catch {
      continue;
    }
    throw new Error(`optional dependency should be omitted from package smoke install: ${optionalName}`);
  }
}

async function runEmbeddingCapsuleSmoke(consumerDir, packageName) {
  await stageConsumerFile(path.join(ROOT_DIR, 'tests/fixtures/consumer-evidence.js'), path.join(consumerDir, 'consumer-evidence.js'), packageName);
  await stageConsumerFile(path.join(ROOT_DIR, 'tests/fixtures/packed-embedding-consumer.js'), path.join(consumerDir, 'embedding-smoke.js'), packageName);
  const fixture = await createSignedCapsuleFixture({ operation: 'embed', manifest: {
    modelId: 'capsule-test-model', modelType: 'embedding', architecture: { hiddenSize: 4 },
    inference: { output: { embeddingPostprocessor: {
      poolingMode: 'last', includePrompt: true, projections: [], normalize: 'l2',
    } } },
  } });
  await fs.writeFile(path.join(consumerDir, 'embedding-fixture.json'), JSON.stringify({
    capsule: fixture.capsule, trustedSigners: { [TEST_CAPSULE_AUTHORITY]: TEST_CAPSULE_PUBLIC_KEY },
    artifacts: [...fixture.artifactBytes].map(([id, bytes]) => [id, [...bytes]]),
  }));
  process.stdout.write(run(process.execPath, ['embedding-smoke.js'], { cwd: consumerDir }));
}

async function runGenerationCapsuleSmoke(consumerDir, packageName) {
  const fixture = await createSignedCapsuleFixture();
  await fs.writeFile(path.join(consumerDir, 'generation-fixture.json'), JSON.stringify({
    capsule: fixture.capsule, trustedSigners: { [TEST_CAPSULE_AUTHORITY]: TEST_CAPSULE_PUBLIC_KEY },
    artifacts: [...fixture.artifactBytes].map(([id, bytes]) => [id, [...bytes]]),
  }));
  await stageConsumerFile(path.join(ROOT_DIR, 'tests/fixtures/packed-generation-consumer.js'), path.join(consumerDir, 'generation-smoke.js'), packageName);
  process.stdout.write(run(process.execPath, ['generation-smoke.js'], { cwd: consumerDir }));
  await stageConsumerFile(path.join(ROOT_DIR, 'tests/fixtures/packed-browser-host-consumer.js'), path.join(consumerDir, 'browser-host-smoke.js'), packageName);
  process.stdout.write(run(process.execPath, ['--conditions=browser', 'browser-host-smoke.js'], { cwd: consumerDir }));
  await fs.writeFile(path.join(consumerDir, 'adapter-fixture.json'), JSON.stringify(await createInstalledAdapterFixture()));
  await fs.writeFile(path.join(consumerDir, 'gpu-generation-fixture.json'), JSON.stringify(await createInstalledTokenSelectionFixture()));
  await stageConsumerFile(path.join(ROOT_DIR, 'tests/fixtures/packed-token-selection-consumer.js'), path.join(consumerDir, 'token-selection-smoke.js'), packageName);
  process.stdout.write(run(process.execPath, ['token-selection-smoke.js'], { cwd: consumerDir }));
}


async function runPartitionApiSmoke(consumerDir, packageJson) {
  await stageConsumerFile(path.join(ROOT_DIR, 'tests/fixtures/packed-partition-consumer.js'), path.join(consumerDir, 'partition-smoke.js'), packageJson.name);
  process.stdout.write(run(process.execPath, ['partition-smoke.js'], { cwd: consumerDir }));
  const installedRoot = path.join(consumerDir, 'node_modules', packageJson.name);
  const policy = JSON.parse(await fs.readFile(path.join(ROOT_DIR, 'tools/policies/runtime-closure-policy.json')));
  const closure = await buildRuntimeClosure(installedRoot, policy);
  const hostOnly = new Set(["src/inference/pipelines/text/execution/layer-partition-contract.js",
    'src/storage/artifact-storage-context.js', 'src/storage/source-storage-context.js']);
  if (!closure.passed || closure.files.some(file => hostOnly.has(file.path))) {
    throw new Error('Installed root import owns an inference or host-storage dependency.');
  }
  // Freshness of the checked-in closure receipt belongs to `npm run runtime:closure:check`, not this smoke.
  for (const suffix of ['.js', '.d.ts']) {
    const name = path.join(installedRoot, 'src/inference/pipelines/text/execution/layer-partition-contract' + suffix);
    await fs.access(name);
  }
  // Reuse the source contract fixture against installed bytes; the execution and
  // resident factory imports use the package's declared public entrypoints.
  for (const relative of ['runtime/resident-piece-acquisition.test.js', 'helpers/capsule-v2-fixture.js']) {
    const target = path.join(consumerDir, 'contracts', relative);
    await fs.mkdir(path.dirname(target), { recursive: true });
    const source = installedContractSource(await fs.readFile(path.join(ROOT_DIR, 'tests', relative), 'utf8'), packageJson.name);
    await fs.writeFile(target, source);
  }
  process.stdout.write(run(process.execPath, ['contracts/runtime/resident-piece-acquisition.test.js'], { cwd: consumerDir }));
  console.log('installed minimal runtime closure and explicit partition entry checks passed');
}

function installedContractSource(source, packageName) {
  return source.replace(/(['"])\.\.\/\.\.\/src\/([^'"]+)\1/gu, (_match, _quote, relative) => {
    const publicEntry = { 'capsule-runtime.js': packageName, 'partitions.js': `${packageName}/partitions` }[relative];
    return JSON.stringify(publicEntry ?? `../../node_modules/${packageName}/src/${relative}`);
  });
}

async function runInstalledGenerationImplementationChecks(consumerDir, packageName) {
  // These reuse implementation fixtures against installed bytes, separately
  // from the public Capsule entrypoint and declaration checks above.
  for (const relative of ['integration/doppler-scoped-session.test.js',
    'inference/generation-output.test.js', 'inference/resident-reasoning-output.test.js']) {
    const target = path.join(consumerDir, 'contracts', relative);
    await fs.mkdir(path.dirname(target), { recursive: true });
    const source = installedContractSource(await fs.readFile(path.join(ROOT_DIR, 'tests', relative), 'utf8'), packageName);
    await fs.writeFile(target, source);
    process.stdout.write(run(process.execPath, [target], { cwd: consumerDir }));
  }
  console.log('installed generation implementation controls passed (synthetic, no model qualification)');
}

async function runCliSmokes(consumerDir, packageJson) {
  const packageDir = path.join(consumerDir, 'node_modules', packageJson.name);
  for (const [name, target] of Object.entries(packageJson.bin ?? {})) {
    run(process.execPath, [path.join(packageDir, target), '--help'], { cwd: consumerDir });
    console.log(`package CLI smoke passed (${name})`);
  }
}

export function parsePackageSmokeArgs(argv) {
  const options = { retain: null, archive: null };
  for (let index = 0; index < argv.length; index += 2) {
    const key = { '--retain': 'retain', '--archive': 'archive' }[argv[index]];
    const value = argv[index + 1];
    if (!key || options[key] || !value || value.startsWith('--')) {
      throw new Error('Usage: node tools/check-packed-package.js [--retain <new-bundle-directory>] [--archive <exact-tarball>]');
    }
    options[key] = path.resolve(value);
  }
  return options;
}

async function main() {
  const options = parsePackageSmokeArgs(process.argv.slice(2));
  const packageJson = options.archive
    ? JSON.parse(run('tar', ['-xOf', options.archive, 'package/package.json']))
    : JSON.parse(await fs.readFile(path.join(ROOT_DIR, 'package.json'), 'utf8'));
  if (packageJson.name !== 'dopplerx') {
    throw new Error('Candidate archive must contain the dopplerx package.');
  }
  const tempRoot = options.retain ?? await fs.mkdtemp(path.join(tmpdir(), 'doppler-package-smoke-'));
  if (options.retain) {
    await fs.mkdir(path.dirname(tempRoot), { recursive: true });
    await fs.mkdir(tempRoot); // Never overwrite an earlier evidence bundle.
  }
  const npmCommand = process.platform === 'win32' ? 'npm.cmd' : 'npm';
  const receipt = {
    evidenceClass: 'installed-package-test', passed: false,
    physicalExecution: false, externalAdoption: false,
    nodeVersion: process.version, platform: process.platform, arch: process.arch,
    npmVersion: null, zlibVersion: process.versions.zlib,
    startedAtUtc: new Date().toISOString(), package: null, failure: null,
  };
  try {
    receipt.npmVersion = run(npmCommand, ['--version']).trim();
    if (options.retain) {
      const source = {
        commit: run('git', ['rev-parse', 'HEAD']).trim(),
        status: run('git', ['status', '--porcelain=v1']),
        runnerSha256: createHash('sha256').update(await fs.readFile(fileURLToPath(import.meta.url))).digest('hex'),
      };
      await fs.writeFile(path.join(tempRoot, 'source-state.json'), JSON.stringify(source, null, 2));
    }
    const packageOutput = options.archive ? null : run(
      npmCommand,
      [
        'pack',
        '--json',
        '--ignore-scripts',
        '--pack-destination',
        tempRoot,
        '--cache',
        path.join(tempRoot, 'npm-cache'),
      ]
    );
    if (packageOutput !== null && !packageOutput.trim()) {
      throw new Error('npm pack returned no JSON package metadata.');
    }
    const archiveBytes = options.archive ? await fs.readFile(options.archive) : null;
    const packed = archiveBytes ? {
      filename: path.basename(options.archive), size: archiveBytes.length,
      integrity: `sha512-${createHash('sha512').update(archiveBytes).digest('base64')}`,
      entryCount: run('tar', ['-tf', options.archive]).trim().split('\n').length, unpackedSize: null,
    } : JSON.parse(packageOutput)[0];
    const tarballPath = path.join(tempRoot, packed.filename);
    if (archiveBytes) await fs.writeFile(tarballPath, archiveBytes, { flag: 'wx' });
    receipt.package = {
      filename: packed.filename, version: packageJson.version, integrity: packed.integrity, sizeBytes: packed.size,
      source: options.archive ? 'provided-immutable-archive' : 'local-npm-pack',
      sha256: createHash('sha256').update(await fs.readFile(tarballPath)).digest('hex'),
    };
    if (options.retain) await fs.writeFile(path.join(tempRoot, 'npm-pack.json'), packageOutput ?? JSON.stringify([packed], null, 2));
    const consumerDir = path.join(tempRoot, 'consumer');
    await fs.mkdir(consumerDir, { recursive: true });
    await fs.writeFile(
      path.join(consumerDir, 'package.json'),
      `${JSON.stringify({ private: true, type: 'module' }, null, 2)}\n`,
      'utf8'
    );
    run(
      npmCommand,
      [
        'install',
        tarballPath,
        '--ignore-scripts',
        '--omit=optional',
        '--offline',
        '--no-audit',
        '--no-fund',
        '--cache',
        path.join(tempRoot, 'npm-cache'),
      ],
      { cwd: consumerDir }
    );

    await assertInstalledFiles(consumerDir, packageJson);
    process.stdout.write(run(process.execPath, [
      path.join(ROOT_DIR, 'tools/sync-conversion-kernel-digests.js'),
      '--check', '--package-root', path.join(consumerDir, 'node_modules', packageJson.name),
    ]));
    await writeImportSmoke(consumerDir, packageJson);
    await stageConsumerFile(path.join(ROOT_DIR, 'tests/fixtures/packed-program-bundle-consumer.js'), path.join(consumerDir, 'program-bundle-smoke.js'), packageJson.name);
    process.stdout.write(run(process.execPath, ['program-bundle-smoke.js'], { cwd: consumerDir }));
    await stageConsumerFile(path.join(ROOT_DIR, 'tests/fixtures/packed-node-provider-consumer.js'), path.join(consumerDir, 'node-provider-smoke.js'), packageJson.name);
    process.stdout.write(run(process.execPath, ['node-provider-smoke.js'], { cwd: consumerDir }));
    await runTrainingApiSmoke(consumerDir, packageJson);
    await runPartitionApiSmoke(consumerDir, packageJson);
    await runCliSmokes(consumerDir, packageJson);
    receipt.applicationFiles = await runElectronCapsuleSmoke(consumerDir, packageJson.name);
    await runEmbeddingCapsuleSmoke(consumerDir, packageJson.name);
    await runGenerationCapsuleSmoke(consumerDir, packageJson.name);
    await runInstalledGenerationImplementationChecks(consumerDir, packageJson.name);
    await writeTypeSmoke(consumerDir, packageJson);
    receipt.passed = true;
    console.log(
      `packed package smoke passed (${packed.entryCount} files, ${packed.size} bytes packed, `
      + `${packed.unpackedSize} bytes unpacked)`
    );
  } catch (error) {
    receipt.failure = { message: error.message, stack: error.stack };
    throw error;
  } finally {
    if (options.retain) {
      receipt.completedAtUtc = new Date().toISOString();
      await fs.writeFile(path.join(tempRoot, 'commands.json'), JSON.stringify(commandLog, null, 2));
      await fs.writeFile(path.join(tempRoot, 'receipt.json'), JSON.stringify(receipt, null, 2));
      console.log(`Package evidence retained: ${tempRoot}`);
    } else {
      await fs.rm(tempRoot, { recursive: true, force: true });
    }
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((error) => {
    console.error(error instanceof Error ? error.stack : String(error));
    process.exitCode = 1;
  });
}
