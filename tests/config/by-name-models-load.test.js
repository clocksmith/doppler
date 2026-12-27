// Every model that load() offers by name has a manifest in this repository that a load accepts as
// far as the tokenizer: the required fields are there. It opens no weights, so it does not see
// wrong digests or missing tensors. npm run registry:by-name:published reads the published copies.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { listQuickstartModels, resolveQuickstartModel } from '../../src/client/doppler-registry.js';
import { findLoadRefusals } from '../helpers/resolve-loaded-inference.js';

const models = await listQuickstartModels();
assert.ok(models.length > 0);
const refused = [];
for (const { modelId } of models) {
  // A model that uses another one's weights pins its published manifest by hash.
  const { hostedSource } = await resolveQuickstartModel(modelId);
  const manifest = fs.readFileSync(hostedSource
    ? `models/hosted-manifests/${hostedSource.expectedManifestHash}.json`
    : `models/local/${modelId}/manifest.json`, 'utf8');
  refused.push(...(await findLoadRefusals(manifest)).map((reason) => `${modelId} ${reason}`));
}
assert.deepEqual(refused, []);

// The check can fail: the same manifest without one required field.
const broken = JSON.parse(fs.readFileSync('models/local/gemma-3-270m-it-q4k-ehf16-af32/manifest.json', 'utf8'));
delete broken.inference.output.logitInputScale;
assert.match((await findLoadRefusals(JSON.stringify(broken))).join(), /logitInputScale/);

console.log(`by-name-models-load.test: ok (${models.length} models)`);
