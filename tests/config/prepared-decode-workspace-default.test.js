// Doppler turns the decode workspace on by itself for the models it was measured to help.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { resolveRuntimeConfig } from '../../src/config/runtime.js';
import { parseManifest } from '../../src/formats/rdrr/parsing.js';
import { settleSpeedSettings } from '../../src/inference/pipelines/text/loading/speed-settings.js';
import { resolveLoadedInference } from '../helpers/resolve-loaded-inference.js';

const MEASURED = ['qwen-3-5-0-8b-q4k-ehaf16', 'qwen-3-5-0-8b-text-q4k-af32'];
// Gemma 3 270M was measured too and did not gain reliably.
const OFF = ['gemma-3-270m-it-q4k-ehf16-af32', 'qwen-3-5-2b-q4k-ehaf16'];
const settleConfig = (runtimeConfig, modelId) => settleSpeedSettings(runtimeConfig, null, { modelId })
  .runtimeConfig.inference.session.usePreparedDecodeWorkspace;
const settle = (modelId, session = {}) => settleConfig(resolveRuntimeConfig({ inference: { session } }), modelId);

const modelIds = JSON.parse(fs.readFileSync('models/catalog.json', 'utf8')).models.map(({ modelId }) => modelId);
for (const modelId of [...MEASURED, ...OFF]) assert.ok(modelIds.includes(modelId), modelId);
assert.deepEqual(modelIds.filter((modelId) => settle(modelId)).sort(), MEASURED);

// The caller's own choice stands, also after the harness resolves the configuration a second time.
for (const usePreparedDecodeWorkspace of [true, false]) {
  for (const modelId of [...MEASURED, ...OFF]) {
    assert.equal(settle(modelId, { usePreparedDecodeWorkspace }), usePreparedDecodeWorkspace);
  }
  const twice = resolveRuntimeConfig(resolveRuntimeConfig({ inference: { session: { usePreparedDecodeWorkspace } } }));
  assert.equal(settleConfig(twice, MEASURED[0]), usePreparedDecodeWorkspace);
}
// The same through a real load.
const load = (modelId, session) => resolveLoadedInference(
  parseManifest(fs.readFileSync(`models/local/${modelId}/manifest.json`, 'utf8')), { inference: { session } });
for (const modelId of [...MEASURED, ...OFF]) {
  assert.equal((await load(modelId, {})).session.usePreparedDecodeWorkspace, MEASURED.includes(modelId), modelId);
  assert.equal((await load(modelId, { usePreparedDecodeWorkspace: false })).session.usePreparedDecodeWorkspace, false, modelId);
}
console.log('prepared-decode-workspace-default.test: ok');
