// Retained artifact identity is checked against the recipe that produced it.
import { canonicalizeLegacyEnumValues } from '../../src/config/legacy-enum-values.js';
// Current candidate recipes have separate kernel identities and require qualification.
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { KERNEL_REF_CONTENT_DIGESTS } from '../../src/config/kernels/kernel-ref-digests.js';
import { isPublishedKernelDigest } from '../helpers/published-kernel-digests.js';

const AF32_MODEL_ID = 'gemma-4-e2b-it-q4k-ehf16-af32-int4ple';
const AF16_MODEL_ID = 'gemma-4-e2b-it-q4k-ehf16-af16-int4ple';

function readJson(filePath) {
  return JSON.parse(fs.readFileSync(filePath, 'utf8'));
}

function stripUndefined(value) {
  if (Array.isArray(value)) {
    return value.map(stripUndefined);
  }
  if (!value || typeof value !== 'object') {
    return value;
  }
  const output = {};
  for (const key of Object.keys(value).sort()) {
    if (value[key] !== undefined) {
      output[key] = stripUndefined(value[key]);
    }
  }
  return output;
}

function hashJson(value) {
  return `sha256:${crypto.createHash('sha256').update(JSON.stringify(stripUndefined(value))).digest('hex')}`;
}

function hashText(value) {
  return `sha256:${crypto.createHash('sha256').update(String(value)).digest('hex')}`;
}

function catalogEntry(catalog, modelId) {
  return catalog.models.find((entry) => entry.modelId === modelId) ?? null;
}

const catalog = readJson('models/catalog.json');
const af16Config = readJson(`src/config/conversion/gemma4/${AF16_MODEL_ID}.json`);
const retainedConfig = readJson('tests/fixtures/gemma4-e2b-int4ple-f16-conversion-source.json');
const af32ManifestPath = path.join('models', 'local', AF32_MODEL_ID, 'manifest.json');
const af16ManifestPath = path.join('models', 'local', AF16_MODEL_ID, 'manifest.json');
const af32ManifestText = fs.readFileSync(af32ManifestPath, 'utf8');
const af32Manifest = JSON.parse(af32ManifestText);
const af16Manifest = canonicalizeLegacyEnumValues(readJson(af16ManifestPath));
const af32Entry = catalogEntry(catalog, AF32_MODEL_ID);
const af16Entry = catalogEntry(catalog, AF16_MODEL_ID);

assert.ok(af32Entry, `${AF32_MODEL_ID}: existing catalog entry must remain present`);
assert.ok(af16Entry, `${AF16_MODEL_ID}: f16 activation catalog entry must be present`);
assert.equal(af16Config.output?.modelBaseId, AF16_MODEL_ID);
assert.equal(af16Manifest.quantizationInfo?.compute, 'f16');
assert.equal(af16Manifest.quantizationInfo?.variantTag, 'q4k-ehf16-af16-vf16-audiof16-pf16-int4ple');
assert.equal(af32Entry.demoPreferredVariantId, AF16_MODEL_ID);
assert.equal(af16Entry.demoVisible, false);
assert.equal(af16Entry.artifactCompleteness, 'weights-ref');
assert.equal(af16Entry.weightsRefAllowed, true);
assert.equal(af16Entry.weightCapsuleId, af32Manifest.artifactIdentity?.weightCapsuleId);
assert.equal(af16Entry.manifestVariantId, af16Manifest.artifactIdentity?.manifestVariantId);
assert.equal(af16Entry.lifecycle?.status?.runtime, 'active');
assert.equal(af16Entry.lifecycle?.status?.tested, 'failed', 'its published manifest states no weightsRef.weightCapsuleId and is refused');

assert.equal(
  af16Manifest.artifactIdentity?.weightCapsuleId,
  af32Manifest.artifactIdentity?.weightCapsuleId,
  'af16 INT4-PLE manifest must reuse the af32 INT4-PLE weight capsule'
);
assert.equal(
  af16Manifest.artifactIdentity?.shardSetHash,
  af32Manifest.artifactIdentity?.shardSetHash,
  'af16 INT4-PLE manifest must reuse the af32 INT4-PLE shard set'
);
assert.notEqual(
  af16Manifest.artifactIdentity?.manifestVariantId,
  af32Manifest.artifactIdentity?.manifestVariantId,
  'af16 INT4-PLE manifest must keep its own manifest variant id'
);

assert.deepEqual(af16Manifest.weightsRef, af16Config.manifest?.weightsRef);
assert.equal(af16Manifest.weightsRef?.artifactRoot, `../${AF32_MODEL_ID}`);
const af32Pre9523KernelDigests = {
  embed: 'sha256:18dce4731aa3c3cbde6a969cc54d63de4e545e7dce43204774323b6bfffc5c41',
  rmsnorm: 'sha256:284d3efb0ad0991fc57ece5f634cbc8a931fcab36f193b2b6832561d4cc79ef1',
  final_norm_stable: 'sha256:284d3efb0ad0991fc57ece5f634cbc8a931fcab36f193b2b6832561d4cc79ef1',
  rope: 'sha256:b2da9d396668981dab9794c2973b668279f768994466b083d2105730555e1a5b',
  attn_decode: 'sha256:91808be35895e921c0fa43fc47bfe8cab69c437c388ab561f595d9dc983f66e1',
  gelu: 'sha256:7f8900b69de5107e4cf424cac0d4de1539591ece34e977ff30f6f7364460ab34',
  attn_head256: 'sha256:4ecdc079e322a770350414244cb383d72ae7ffa47ed620c64ff425c93413e97a',
  sample: 'sha256:7ff3dd675b4737d920e0b3889e15c4fedde8410a353bbc6d4651db76ce69eb9b',
};
let preRebindAf32ManifestText = af32ManifestText;
for (const [id, priorDigest] of Object.entries(af32Pre9523KernelDigests)) {
  const kernel = af32Manifest.inference?.execution?.kernels?.[id];
  assert.ok(isPublishedKernelDigest(kernel, kernel.digest), `${id}: unexpected manifest kernel digest ${kernel.digest}`);
  preRebindAf32ManifestText = preRebindAf32ManifestText.replaceAll(kernel.digest, priorDigest);
}
assert.equal(af16Manifest.weightsRef?.manifestDigest, hashText(preRebindAf32ManifestText));
assert.equal(af16Manifest.weightsRef?.shardSetHash, af32Manifest.artifactIdentity?.shardSetHash);
assert.equal(af16Manifest.artifactIdentity?.conversionConfigDigest, hashJson(retainedConfig));
assert.equal(af16Manifest.conversion?.conversionConfigDigest, hashJson(retainedConfig));
assert.equal(hashJson(retainedConfig), 'sha256:b7961c6c2c0fa75a51db4eb689e737c88d70231c86a5a0d13c093be6af7d607f');
assert.notEqual(hashJson(af16Config), hashJson(retainedConfig));
const currentWithRetainedKernel = structuredClone(af16Config);
currentWithRetainedKernel.execution.kernels.gelu.digest = retainedConfig.execution.kernels.gelu.digest;
const digestRebindings = {
  // 17dc3b3a: flatten large gather/split dispatches across workgroup rows.
  'sha256:ce77263ace3099526665174b0fba1d93696bf782268d172d6b71b63a8021338d':
    'sha256:5a6922136dad0cf05059533f24ea0989875c3659b464dfc7528518d57ce1e0c1',

  ...readJson('artifacts/release-kernel-digests-2026-09-12/recipe-digest-rebindings.json'),
  ...readJson('artifacts/recovery-20261009/numerical-digest-rebindings.json'),
  ...readJson('artifacts/numerical-20261010/digest-rebindings.json'),
  'sha256:284d3efb0ad0991fc57ece5f634cbc8a931fcab36f193b2b6832561d4cc79ef1':
    'sha256:4f4d144735bdff86b8567346ba7ea7b82fe68a2ac9656ba1577106158af9bc7c',
  'sha256:5631ce6f19f805c7ac85722bac17365048bc7b9e2c422f3ef9477b63cb8dad62':
    'sha256:c434473d64a163eddbb6fc349aec944e4bef6b067170acdf4d55daf92f1932bf',
  // b557333e7: WGSL uniform/helper identifier cleanup.
  'sha256:abd19bc08ad668a7cad562e2bc0a4be1aa8827ad4300d8d474b7fc2af4c27117':
    'sha256:4dbfb0a9ca0fb6047a01618f0374b445c243774d039407acdf41b0711ea8eaf4',
  'sha256:7ff3dd675b4737d920e0b3889e15c4fedde8410a353bbc6d4651db76ce69eb9b':
    'sha256:f2377b2a58c2eeb695a6f6f7ad877630bdba5e74d5dc1a8d919cd73b360d4870',
  // 4c7a1e2a8 + 44a0dcf0e: 64-lane streaming attention and coalesced f16w_f32a matmul.
  'sha256:c3ec920699a81ee6df04a64eb0ea2477bec168ebb809af29f2d4b0924a4bdf8f':
    'sha256:5f7ed2bb29f8aa3654de6fe0eba6843eefc7aca5ccf0200f5752c16be19b5004',
  'sha256:027a8f1cd9713cbe0b0ada160bd175e0542bb90896ad85441b023522d9a1befc':
    'sha256:9594fc97a64faa1c12d4634b18ae6bb9f2cacf1163d3002555a9d928cb5641d2',
  // 2D d-split prefill attention replaced the 1D per-query loop in attention_head512_f16kv.wgsl.
  'sha256:fe8bc99230a5ee4c969ba1cf9eca289ad936d14f1f87c12a7ca95640cdd8d89e':
    'sha256:e897b0c1097c75f6f4ebe1c14ef82fff2b15d4057fb1c597bde1b21a06473089',
  // 2D d-split prefill attention replaced the 1D tiled loop in attention_small_f16kv.wgsl.
  'sha256:ad3bb913c17167eb28fefc6abd24602ea0f148bc22a2b5f437eeffcc6f7fc668':
    'sha256:7cedc612add74e9995bc71d50fbf1eee723f13a5560a9a3f410893c27da8b635',
  // Cooperative multi-column / vec4 F16 GEMV (matmul_gemv_subgroup.wgsl).
  'sha256:e41f94574d5ac54dd2710036da5d5acc643a483b79b2d74b86825efdaaa7438f':
    'sha256:a557a893214accf014e6127bb0d31046fede238aefc2b80bb45103f8ec950da7',
  'sha256:2ea9aea659367210fbf61d922c0d4ee17cdac68ffb506b3bc5516e498071e011':
    'sha256:d48e12890daf71f89001a2e71e46acb3544a2bc229ea7df692fd4dc4028fe585',
  // Vectorized chunked shared-A Q4_K batched multicol shared prefill matmul (and row-invariant loop update).
  'sha256:142817adcacb28750a92793996cd15c2d9fe13d03e0c2d0aadf3e674dc7a35d6':
    'sha256:f8b4a1f43e985359eef04470aea453cdfd043728c0210f97cdfa9d6d4754af47',
};
for (const [id, kernel] of Object.entries(retainedConfig.execution.kernels)) {
  if (kernel.digest in digestRebindings) {
    assert.equal(currentWithRetainedKernel.execution.kernels[id].digest,
      `sha256:${KERNEL_REF_CONTENT_DIGESTS[`${kernel.kernel}#${kernel.entry}`]}`);
    currentWithRetainedKernel.execution.kernels[id].digest = kernel.digest;
  }
}
// 5122308e6 + a76f1add6 + 56e3abbd: retained artifact identity stays unchanged while live config makes weightsRef, audio feature_extractor, and modelType explicit.
currentWithRetainedKernel.manifest.weightsRef.manifestDigest = retainedConfig.manifest.weightsRef.manifestDigest;
delete currentWithRetainedKernel.manifest.audioConfig.feature_extractor;
assert.equal(currentWithRetainedKernel.modelType, 'gemma4');
delete currentWithRetainedKernel.modelType;
assert.deepEqual(currentWithRetainedKernel, canonicalizeLegacyEnumValues(retainedConfig),
  'Only the kebab-case enum spellings, the GELU identity, explicit RMS, WideTile, RoPE and attention arithmetic changes, gather/split dispatch geometry, explicit runtime pipeline, and recorded digest repairs may differ.');

assert.deepEqual(
  af16Manifest.inference?.session?.compute?.defaults,
  {
    activationDtype: 'f16',
    mathDtype: 'f16',
    accumDtype: 'f16',
    outputDtype: 'f16',
  },
  'af16 INT4-PLE session defaults must make the f16 lane explicit'
);
assert.equal(af16Manifest.inference?.session?.perLayerInputs?.materialization, 'range-backed');
assert.equal(af16Manifest.inference?.session?.perLayerInputs?.hotCache?.outputDtype, 'f16');
assert.equal(af16Config.execution?.kernels?.embed?.kernel, 'gather_split8_f16_vec4_f16_out.wgsl');
assert.equal(af16Config.execution?.kernels?.embed?.entry, 'gather_vec4_f16_out');
assert.equal(af16Manifest.inference?.execution?.kernels?.embed?.kernel, 'gather_split8_f16_vec4_f16_out.wgsl');
assert.equal(af16Manifest.inference?.execution?.kernels?.embed?.entry, 'gather_vec4_f16_out');

console.log('gemma4-e2b-int4ple-f16-variant-identity.test: ok');
