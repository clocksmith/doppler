import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  listQuickstartModels,
  resolveQuickstartModel,
} from '../../src/client/doppler-registry.js';

const models = await listQuickstartModels();
assert.ok(models.length > 0, 'quickstart registry must list hosted models');

for (const entry of models) {
  assert.ok(entry.sourceCheckpointId, `${entry.modelId}: sourceCheckpointId missing`);
  assert.ok(entry.weightCapsuleId, `${entry.modelId}: weightCapsuleId missing`);
  assert.ok(entry.manifestVariantId, `${entry.modelId}: manifestVariantId missing`);
  assert.equal(entry.artifactCompleteness, 'complete');
  assert.equal(entry.runtimePromotionState, 'manifest-owned');
  assert.equal(entry.weightsRefAllowed, false);
  assert.ok(entry.classification, `${entry.modelId}: classification missing`);
  assert.ok(entry.typeCluster?.id, `${entry.modelId}: type cluster missing`);
}

// Not offered while the published copy cannot be loaded or computes wrongly. The catalog says why.
{
  const catalog = JSON.parse(fs.readFileSync('models/catalog.json', 'utf8')).models;
  for (const [alias, modelId, reason] of [
    ['gemma4-e2b', 'gemma-4-e2b-it-q4k-ehf16-af32', /published copy cannot be loaded/],
  ]) {
    const { quickstart, aliases, lifecycle } = catalog.find((entry) => entry.modelId === modelId);
    assert.ok(aliases.includes(alias));
    assert.deepEqual([quickstart, lifecycle.status.tested, lifecycle.tested.result], [false, 'failed', 'fail']);
    assert.match(lifecycle.tested.notes, reason);
    await assert.rejects(resolveQuickstartModel(alias), /Unknown quickstart model/);
  }
}

// Restored EmbeddingGemma resolves by name to the updated HF revision
{
  const entry = await resolveQuickstartModel('embeddinggemma-300m');
  assert.equal(entry.modelId, 'google-embeddinggemma-300m-q4k-ehf16-af32');
  assert.equal(entry.hf.revision, '1653236ae6b91e5819ebbd22ea6d3622c95880c8');
  assert.ok(entry.modes.includes('embedding'));
}

// Restored Gemma 3 1B resolves by name to the updated HF revision
{
  const entry = await resolveQuickstartModel('gemma3-1b');
  assert.equal(entry.modelId, 'gemma-3-1b-it-q4k-ehf16-af32');
  assert.equal(entry.hf.revision, '67a7bab09bf0d2ab879704c73990cf6f0e51a9ff');
  assert.ok(entry.modes.includes('text'));
}

// Alias resolution
{
  const entry = await resolveQuickstartModel('gemma4-e2b-int4ple');
  assert.equal(entry.modelId, 'gemma-4-e2b-it-q4k-ehf16-af32-int4ple');
  assert.ok(entry.modes.includes('text'));
  assert.ok(entry.modes.includes('vision'));
}

// HF coordinates present
{
  const entry = await resolveQuickstartModel('gemma4-e2b-int4ple');
  assert.ok(entry.hf);
  assert.ok(entry.hf.revision.length > 0);
  assert.ok(entry.hf.path.includes('gemma-4-e2b'));
}

{
  const entry = await resolveQuickstartModel('qwen3-0.8b');
  assert.equal(entry.modelId, 'qwen-3-5-0-8b-q4k-ehaf16');
  assert.ok(entry.modes.includes('text'));
  assert.ok(entry.hf.path.includes('qwen-3-5-0-8b'));
  assert.equal(entry.sizeBytes, 1_146_048_704 + 214_247 + 9_088_480); // shards, manifest, tokenizer
}

{
  const entry = await resolveQuickstartModel('qwen3-2b');
  assert.equal(entry.modelId, 'qwen-3-5-2b-q4k-ehaf16');
  assert.ok(entry.modes.includes('text'));
  assert.ok(entry.hf.path.includes('qwen-3-5-2b'));
  assert.equal(entry.sizeBytes, 2_078_134_976 + 183_935 + 9_088_480); // shards, manifest, tokenizer
}

// Unknown model throws
await assert.rejects(
  () => resolveQuickstartModel('nonexistent-model'),
  /Unknown quickstart model/
);

console.log('quickstart-registry-models.test: ok');
