import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {
  exportProgramBundle,
  verifyClosedProgramBundle,
  writeProgramBundle,
} from '../../src/tooling/program-bundle.js';
import { KERNEL_REF_CONTENT_DIGESTS } from '../../src/config/kernels/kernel-ref-digests.js';
import { computeHash } from '../../src/storage/shard-manager.js';
import { sha256BytesHex } from '../../src/formats/sha256.js';

const repoRoot = process.cwd();
const tmpRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'doppler-program-bundle-'));
const fixtureRoot = path.join(tmpRoot, 'fixture');
const modelDir = path.join(fixtureRoot, 'model');
const reportDir = path.join(fixtureRoot, 'reports');
await fs.mkdir(modelDir, { recursive: true });
await fs.mkdir(reportDir, { recursive: true });

const gatherDigest = `sha256:${KERNEL_REF_CONTENT_DIGESTS['gather.wgsl#main']}`;
const mechanismDigest = `sha256:${KERNEL_REF_CONTENT_DIGESTS['activation_static_qdq.wgsl#main']}`;
const manifestPath = path.join(modelDir, 'manifest.json');
const reportPath = path.join(reportDir, 'report.json');
const conversionConfigPath = path.join(fixtureRoot, 'conversion.json');
const promptTokenDigest = `sha256:${'a'.repeat(64)}`;
const logitsDigest = `sha256:${'b'.repeat(64)}`;
const kvByteDigest = `sha256:${'c'.repeat(64)}`;
const kvKeyDigest = `sha256:${'d'.repeat(64)}`;
const kvValueDigest = `sha256:${'e'.repeat(64)}`;
await fs.writeFile(path.join(modelDir, 'tokenizer.json'), '{"model":"unit"}\n', 'utf8');
await fs.writeFile(conversionConfigPath, '{"modelId":"unit-model"}\n', 'utf8');
await fs.writeFile(manifestPath, `${JSON.stringify({
  version: 1,
  modelId: 'unit-model',
  modelType: 'llm',
  hashAlgorithm: 'sha256',
  shards: [
    {
      index: 0,
      filename: 'shard_00000.bin',
      size: 16,
      hash: '1'.repeat(64),
      offset: 0,
    },
  ],
  tokenizer: {
    type: 'bundled',
    file: 'tokenizer.json',
  },
  inference: {
    schema: 'doppler.execution/v1',
    execution: {
      kernels: {
        embed: {
          kernel: 'gather.wgsl',
          entry: 'main',
          digest: gatherDigest,
        },
        embed_alias: {
          kernel: 'gather.wgsl',
          entry: 'main',
          digest: gatherDigest,
        },
        mechanism: {
          kernel: 'activation_static_qdq.wgsl',
          entry: 'main',
          digest: mechanismDigest,
        },
      },
      mechanismKernels: ['mechanism'],
      preLayer: [['embed', 'embed_alias']],
      decode: [],
      prefill: [],
      postLayer: [],
    },
  },
}, null, 2)}\n`, 'utf8');
await fs.writeFile(reportPath, `${JSON.stringify({
  mode: 'debug',
  workload: 'inference',
  suite: 'debug',
  modelId: 'unit-model',
  timestamp: '2026-04-22T00:00:00.000Z',
  results: [{ name: 'generation', passed: true }],
  metrics: {
    prompt: 'The sky is',
    maxTokens: 1,
    tokensGenerated: 1,
    prefillMs: 1.5,
    decodeMs: 2.5,
    prefillTokens: 3,
    decodeTokens: 1,
    generationDiagnostics: {
      preview: [{ id: 42, text: ' blue', fallbackText: ' blue' }],
      total: 1,
      omitted: 0,
    },
    referenceTranscript: {
      generationConfig: {
        maxTokens: 1,
        temperature: 0,
        topK: 1,
        topP: 1,
        repetitionPenalty: 1,
        repetitionPenaltyWindow: 0,
        seed: 0,
        useChatTemplate: false,
      },
      prompt: {
        identity: 'The sky is',
        hash: `sha256:${'f'.repeat(64)}`,
        tokenIdsHash: promptTokenDigest,
        tokenCount: 3,
      },
      kvCache: {
        mode: 'stats+sha256-layer-kv-bytes',
        layout: 'contiguous',
        kvDtype: 'f16',
        seqLen: 4,
        maxSeqLen: 8,
        usedBytes: 64,
        allocatedBytes: 128,
        counters: null,
        byteDigestMode: 'sha256-layer-kv-bytes',
        byteDigest: kvByteDigest,
        byteDigests: [{
          layer: 0,
          seqLen: 4,
          keyBytes: 32,
          valueBytes: 32,
          keyDigest: kvKeyDigest,
          valueDigest: kvValueDigest,
        }],
      },
      logits: {
        mode: 'sha256-per-step',
        perStepDigests: [logitsDigest],
        steps: [{
          index: 0,
          tokenId: 42,
          inputTokenCount: 3,
          dtype: 'f32',
          elementCount: 8,
          digest: logitsDigest,
        }],
      },
    },
    sourceParity: {
      schema: 'doppler.source-token-parity/v1',
      status: 'passed',
      expectedTranscriptPath: 'reports/source.json',
      expectedTranscriptHash: `sha256:${'0'.repeat(64)}`,
      sourceModel: 'source/model',
      sourceRevision: 'source-revision',
      sampling: 'greedy',
      prompt: { passed: true, expectedCount: 3, observedCount: 3, firstMismatchIndex: null },
      generation: { passed: true, expectedCount: 1, observedCount: 1, firstMismatchIndex: null },
    },
  },
  output: ' blue',
}, null, 2)}\n`, 'utf8');

const bundle = await exportProgramBundle({
  repoRoot,
  manifestPath,
  modelDir,
  referenceReportPath: reportPath,
  conversionConfigPath,
  createdAtUtc: '2026-04-22T00:00:00.000Z',
});

assert.equal(bundle.modelId, 'unit-model');
assert.equal(bundle.artifacts.filter((artifact) => artifact.role === 'weight-shard').length, 1);
assert.equal(bundle.wgslModules.length, 2);
assert.equal(bundle.wgslModules.find((module) => module.id === 'embed_alias')?.digest, gatherDigest);
assert.equal(bundle.wgslModules.find((module) => module.id === 'mechanism')?.digest, mechanismDigest);
assert.deepEqual(bundle.execution.kernelClosure.reachableKernelIds, ['embed_alias', 'mechanism']);
assert.equal(bundle.execution.kernelClosure.expandedStepCount, 1);
assert.equal(bundle.execution.steps[0].kernelId, 'embed_alias');
assert.equal(bundle.referenceTranscript.output.tokensGenerated, 1);
assert.equal(bundle.referenceTranscript.sourceParity.status, 'passed');
assert.equal(bundle.referenceTranscript.phase.prefillTokens, 3);
assert.equal(bundle.referenceTranscript.prompt.tokenIdsHash, promptTokenDigest);
assert.equal(bundle.referenceTranscript.prompt.tokenCount, 3);
assert.equal(bundle.referenceTranscript.logits.mode, 'sha256-per-step');
assert.deepEqual(bundle.referenceTranscript.logits.perStepDigests, [logitsDigest]);
assert.equal(bundle.referenceTranscript.kvCache.byteDigest, kvByteDigest);
assert.equal(bundle.referenceTranscript.kvCache.byteDigests[0].keyDigest, kvKeyDigest);

const blake3ManifestPath = path.join(modelDir, 'manifest-blake3.json');
const blake3Manifest = JSON.parse(await fs.readFile(manifestPath, 'utf8'));
blake3Manifest.hashAlgorithm = 'blake3';
const shardPath = path.join(modelDir, 'shard_00000.bin');
const shardBytes = Uint8Array.from({ length: 16 }, (_, index) => index);
await fs.writeFile(shardPath, shardBytes);
blake3Manifest.shards[0].hash = await computeHash(shardBytes, 'blake3');
await fs.writeFile(blake3ManifestPath, `${JSON.stringify(blake3Manifest, null, 2)}\n`, 'utf8');
const exportBlake3 = () => exportProgramBundle({
  repoRoot,
  manifestPath: blake3ManifestPath,
  modelDir,
  referenceReportPath: reportPath,
  conversionConfigPath,
  createdAtUtc: '2026-04-22T00:00:00.000Z',
});
const blake3Bundle = await exportBlake3();
const convertedShard = blake3Bundle.artifacts.find((artifact) => artifact.role === 'weight-shard');
assert.equal(convertedShard.hash, `sha256:${sha256BytesHex(shardBytes)}`);
assert.equal(convertedShard.sizeBytes, shardBytes.byteLength);
assert.notEqual(convertedShard.hash, `sha256:${blake3Manifest.shards[0].hash}`,
  'Export must verify source bytes and compute SHA-256, not relabel a BLAKE3 digest');

const corruptShard = shardBytes.slice();
corruptShard[0] ^= 1;
await fs.writeFile(shardPath, corruptShard);
await assert.rejects(exportBlake3, /source shard shard_00000.bin hash\/size mismatch/);
await fs.writeFile(shardPath, shardBytes.subarray(1));
await assert.rejects(exportBlake3, /source shard shard_00000.bin hash\/size mismatch/);
await fs.writeFile(shardPath, shardBytes);

blake3Manifest.shards[0].size += 1;
await fs.writeFile(blake3ManifestPath, JSON.stringify(blake3Manifest), 'utf8');
await assert.rejects(exportBlake3, /source shard shard_00000.bin hash\/size mismatch/);
blake3Manifest.shards[0].size = shardBytes.byteLength;
blake3Manifest.shards[0].hash = `blake3:${blake3Manifest.shards[0].hash}`;
await fs.writeFile(blake3ManifestPath, JSON.stringify(blake3Manifest), 'utf8');
assert.equal(
  (await exportBlake3()).artifacts.find((artifact) => artifact.role === 'weight-shard').hash,
  convertedShard.hash,
);
blake3Manifest.hashAlgorithm = 'unsupported';
await fs.writeFile(blake3ManifestPath, JSON.stringify(blake3Manifest), 'utf8');
await assert.rejects(exportBlake3, /requires an explicit supported hashAlgorithm/);

const writtenBundlePath = path.join(fixtureRoot, 'closed', 'program-bundle.json');
const written = await writeProgramBundle({
  repoRoot,
  manifestPath,
  modelDir,
  referenceReportPath: reportPath,
  conversionConfigPath,
  createdAtUtc: '2026-04-22T00:00:00.000Z',
  outputPath: writtenBundlePath,
});
const closed = await verifyClosedProgramBundle(writtenBundlePath);
assert.equal(closed.ok, true);
assert.equal(closed.files.length, written.bundle.package.files.length);
assert.ok(closed.files.some((file) => file.role === 'wgsl-source'));
assert.ok(closed.files.some((file) => file.role === 'host-source'));
assert.ok(written.bundle.host.entrypoints[0].module.endsWith('.js'));

const tamperedFile = closed.files.find((file) => file.role === 'wgsl-source');
await fs.appendFile(tamperedFile.absolutePath, '// tampered\n', 'utf8');
await assert.rejects(
  () => verifyClosedProgramBundle(writtenBundlePath),
  /hash\/size mismatch/,
);

await fs.writeFile(path.join(reportDir, 'manual-receipt.json'), `${JSON.stringify({
  suite: 'debug',
  modelId: 'unit-model',
  results: [{ name: 'generation', passed: true }],
  notes: 'manual receipt without token transcript',
}, null, 2)}\n`, 'utf8');

await assert.rejects(
  () => exportProgramBundle({
    repoRoot,
    manifestPath,
    modelDir,
    referenceReportPath: path.join(reportDir, 'manual-receipt.json'),
    conversionConfigPath,
  }),
  /reference report must include metrics/
);

const staleGeluManifest = JSON.parse(await fs.readFile(manifestPath, 'utf8'));
staleGeluManifest.inference.execution.kernels.rmsnorm = {
  kernel: 'rmsnorm.wgsl',
  entry: 'main',
  digest: `sha256:${KERNEL_REF_CONTENT_DIGESTS['rmsnorm.wgsl#main']}`,
};
staleGeluManifest.inference.execution.kernels.gelu = {
  kernel: 'gelu.wgsl',
  entry: 'main',
  digest: `sha256:${'0'.repeat(64)}`,
};
staleGeluManifest.inference.execution.mechanismKernels.push('rmsnorm', 'gelu');
const staleGeluManifestPath = path.join(modelDir, 'stale-gelu-manifest.json');
await fs.writeFile(staleGeluManifestPath, JSON.stringify(staleGeluManifest));
await assert.rejects(
  () => exportProgramBundle({
    repoRoot,
    manifestPath: staleGeluManifestPath,
    modelDir,
    referenceReportPath: reportPath,
    conversionConfigPath,
  }),
  /kernel digest mismatch for gelu\.wgsl#main/
);

// Test missing prompt metadata independently of retained shader identities.
const noPromptReport = JSON.parse(await fs.readFile(reportPath, 'utf8'));
delete noPromptReport.metrics.prompt;
delete noPromptReport.metrics.promptInput;
delete noPromptReport.metrics.referenceTranscript.prompt;
const noPromptPath = path.join(reportDir, 'missing-prompt.json');
await fs.writeFile(noPromptPath, JSON.stringify(noPromptReport));
await assert.rejects(() => exportProgramBundle({
  repoRoot, manifestPath, modelDir, referenceReportPath: noPromptPath, conversionConfigPath,
}), /reference report must include metrics\.prompt or metrics\.promptInput/);

const unsafeHostPath = path.join(fixtureRoot, 'unsafe-host.js');
await fs.writeFile(
  unsafeHostPath,
  'export function createTextGenerationProgram() { return fetch("https://example.test"); }\n',
  'utf8',
);
await assert.rejects(
  () => exportProgramBundle({
    repoRoot,
    manifestPath,
    modelDir,
    referenceReportPath: reportPath,
    conversionConfigPath,
    host: {
      entrypoints: [{
        id: 'unsafe-host',
        module: path.relative(repoRoot, unsafeHostPath),
        export: 'createTextGenerationProgram',
        role: 'model-orchestration',
      }],
    },
  }),
  /references a network API/,
);

// Capsules name the host module by the digest of its bytes, so an edit to it, even to a
// comment, stops the ones already made from matching the source.
const madeBundle = JSON.parse(await fs.readFile('examples/document-search/capsules/embedding/artifacts/program-bundle.json', 'utf8'));
const madeHost = madeBundle.host.entrypoints.find((entry) => entry.id === 'text-generation');
assert.equal(`sha256:${await sha256BytesHex(await fs.readFile('src/tooling/program-bundle-host.js'))}`, madeHost.sourceHash,
  'src/tooling/program-bundle-host.js must keep the bytes that existing Capsules name');

await fs.rm(tmpRoot, { recursive: true, force: true });

console.log('program-bundle-exporter.test: ok');
