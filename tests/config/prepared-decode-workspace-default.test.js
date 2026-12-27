// Doppler turns the decode workspace on by itself for the one model it was measured on.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { resolveRuntimeConfig } from '../../src/config/runtime.js';
import { parseManifest } from '../../src/formats/rdrr/parsing.js';
import { resolvePreparedDecodeWorkspace } from '../../src/inference/pipelines/text/execution/execution-plan.js';
import { resolveLoadedInference } from '../helpers/resolve-loaded-inference.js';

const MEASURED = 'qwen-3-5-0-8b-q4k-ehaf16';
const settle = (modelId, session = {}) => resolvePreparedDecodeWorkspace(
  resolveRuntimeConfig({ inference: { session } }), modelId).inference.session.usePreparedDecodeWorkspace;

const modelIds = JSON.parse(fs.readFileSync('models/catalog.json', 'utf8')).models.map(({ modelId }) => modelId);
assert.ok(modelIds.includes(MEASURED));
assert.deepEqual(modelIds.filter((modelId) => settle(modelId)), [MEASURED]);

// The caller's own choice stands, also after the harness resolves the configuration a second time.
for (const usePreparedDecodeWorkspace of [true, false]) {
  for (const modelId of [MEASURED, 'qwen-3-5-2b-q4k-ehaf16']) {
    assert.equal(settle(modelId, { usePreparedDecodeWorkspace }), usePreparedDecodeWorkspace);
  }
  const twice = resolveRuntimeConfig(resolveRuntimeConfig({ inference: { session: { usePreparedDecodeWorkspace } } }));
  assert.equal(resolvePreparedDecodeWorkspace(twice, MEASURED).inference.session.usePreparedDecodeWorkspace, usePreparedDecodeWorkspace);
}
// The same through a real load.
const load = (modelId, session) => resolveLoadedInference(
  parseManifest(fs.readFileSync(`models/local/${modelId}/manifest.json`, 'utf8')), { inference: { session } });
assert.equal((await load(MEASURED, {})).session.usePreparedDecodeWorkspace, true);
assert.equal((await load(MEASURED, { usePreparedDecodeWorkspace: false })).session.usePreparedDecodeWorkspace, false);
assert.equal((await load('qwen-3-5-2b-q4k-ehaf16', {})).session.usePreparedDecodeWorkspace, false);
console.log('prepared-decode-workspace-default.test: ok');
