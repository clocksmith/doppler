// Session fields that only say how fast to run come from the caller, else from Doppler's rule, and
// never from the model's manifest. Every case below is a real load, as far as the tokenizer.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { resetRuntimeConfig, resolveRuntimeConfig, setRuntimeConfig } from '../../src/config/runtime.js';
import { parseManifest } from '../../src/formats/rdrr/parsing.js';
import { capableDevice, resolveLoadedInference } from '../helpers/resolve-loaded-inference.js';

const read = (modelId) => JSON.parse(fs.readFileSync(`models/local/${modelId}/manifest.json`, 'utf8'));
const load = async (manifest, config) => resolveLoadedInference(parseManifest(JSON.stringify(manifest)), config, capableDevice);
const asking = (manifest, session) => {
  const copy = structuredClone(manifest);
  Object.assign(copy.inference.session, session);
  return copy;
};
const self = { mode: 'self', tokens: 1, verify: 'greedy', threshold: null, rollbackOnReject: true };
const SMALL = 'gemma-3-270m-it-q4k-ehf16-af32';
const QWEN = 'qwen-3-5-0-8b-q4k-ehaf16';
const E2B = 'gemma-4-e2b-it-q4k-ehf16-af32-int4ple';

// [field, model, what its manifest asks for, what runs, what a caller may choose instead]
const CASES = [
  ['prefillChunkSubmitMode', QWEN, 'async', 'sync', 'async'],
  ['prefillTokenChunkSize', SMALL, 64, null, 32],
  ['speculation', SMALL, self, 'none', self],
  ['speculation', QWEN, { ...self, mode: 'none' }, 'self', { ...self, mode: 'none' }],
  ['useWideTileQ4KPrefill', SMALL, true, false, true],
  ['useWideTileQ4KPrefill', E2B, false, true, false],
  ['retainQ4KMaterialization', SMALL, true, false, true],
  ['skipEmbeddingKVCacheWrites', SMALL, true, false, true],
  ['skipEmbeddingKVCacheWrites', 'google-embeddinggemma-300m-q4k-ehf16-af32', false, true, false],
  ['usePreparedDecodeWorkspace', SMALL, true, false, true],
  ['usePreparedDecodeWorkspace', QWEN, false, true, false],
];
const valueOf = (field, inference) => (field === 'speculation' ? inference.session.speculation?.mode : inference.session[field]);

for (const [field, modelId, wish, expected, choice] of CASES) {
  const manifest = asking(read(modelId), { [field]: wish });
  const unset = field === 'speculation' ? { mode: null } : null;
  const chosen = field === 'speculation' ? choice.mode : choice;
  const label = `${field}, ${modelId}`;
  assert.equal(valueOf(field, await load(manifest, null)), expected, `${label}: plain`);
  assert.equal(valueOf(field, await load(manifest, {})), expected, `${label}: empty configuration`);
  assert.equal(valueOf(field, await load(manifest, { inference: { session: { [field]: unset } } })), expected, `${label}: null is no choice`);
  // Every default in a complete configuration counts as chosen, except null. EmbeddingGemma's
  // kernels need another cache format than the default, so it refuses such a configuration.
  if (manifest.modelType !== 'embedding') {
    assert.equal(valueOf(field, await load(manifest, resolveRuntimeConfig({}))), expected, `${label}: complete configuration`);
  }
  const session = { [field]: choice };
  assert.equal(valueOf(field, await load(manifest, { inference: { session } })), chosen, `${label}: chosen`);
  // The commands install their complete configuration this way.
  try {
    setRuntimeConfig(resolveRuntimeConfig({}));
    assert.equal(valueOf(field, await load(manifest, null)), expected, `${label}: command`);
    setRuntimeConfig(resolveRuntimeConfig({ inference: { session } }));
    assert.equal(valueOf(field, await load(manifest, null)), chosen, `${label}: chosen in a command`);
  } finally {
    resetRuntimeConfig();
  }
}
// Async submission once was the rule for two of these models on AMD and Intel GPUs, and a prompt of 3,000
// tokens did not answer. It is the caller's choice alone, whatever the model and the GPU.
const offered = JSON.parse(fs.readFileSync('src/config/quickstart-registry.json', 'utf8')).models.map((model) => model.modelId);
assert.ok(offered.includes(QWEN) && offered.length >= 8);
for (const modelId of offered) {
  // Rules go by the model's name. Two offered files have no manifest here and borrow Qwen's.
  const manifest = asking(fs.existsSync(`models/local/${modelId}/manifest.json`) ? read(modelId) : { ...read(QWEN), modelId }, { prefillChunkSubmitMode: 'async' });
  for (const gpu of ['amd/rdna-2', 'amd/rdna-3', 'amd', 'intel/xe-2lpg', 'intel/gen-12lp', 'intel', 'nvidia/lovelace', 'apple/metal-3', 'unknown']) {
    const mode = async (config) => (await resolveLoadedInference(parseManifest(JSON.stringify(manifest)), config, capableDevice, gpu)).session.prefillChunkSubmitMode;
    for (const config of [null, {}]) assert.equal(await mode(config), 'sync', `${modelId}, ${gpu}, ${JSON.stringify(config)}`);
    assert.equal(await mode({ inference: { session: { prefillChunkSubmitMode: 'async' } } }), 'async', `${modelId}, ${gpu}: chosen`);
  }
}

// null switches speculation off, also where the rule says self.
assert.equal((await load(read(QWEN), { inference: { session: { speculation: null } } })).session.speculation, null);

// A plain load and one with an empty configuration resolve every inference setting alike.
let compared = 0;
for (const modelId of fs.readdirSync('models/local')) {
  if (!fs.existsSync(`models/local/${modelId}/manifest.json`)) continue;
  const results = [];
  for (const config of [null, {}]) results.push(await load(read(modelId), config).catch((error) => error.message));
  if (typeof results[0] === 'string') continue;
  assert.deepEqual(results[0], results[1], modelId);
  compared += 1;
}
assert.ok(compared >= 20, `only ${compared} manifests were compared`);
console.log(`speed-settings.test: ok (${compared} manifests)`);
