// Doppler turns the decode workspace on by itself for the one model it was measured on.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { resolveRuntimeConfig } from '../../src/config/runtime.js';
import { resolvePreparedDecodeWorkspace } from '../../src/inference/pipelines/text/execution/execution-plan.js';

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
console.log('prepared-decode-workspace-default.test: ok');
