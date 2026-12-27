// A manifest file states its attention window as inference.attention.window, which DopplerX 0.2.18 refuses.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { readManifestFormat, writeManifestFormat } from '../../src/config/manifest-format.js';
import { resolveModelSource } from '../../src/client/runtime/model-source.js';
import { validateManifestInference } from '../../src/config/schema/index.js';
import { serializeManifest } from '../../src/formats/rdrr/manifest.js';
import { parseManifest } from '../../src/formats/rdrr/parsing.js';
import { validateManifest } from '../../src/formats/rdrr/validation.js';
import { registerPipeline } from '../../src/inference/pipelines/registry.js';
import { createPipeline } from '../../src/inference/pipelines/text.js';
import { parseModelConfigFromManifest } from '../../src/inference/pipelines/text/config.js';
import { refreshManifestIntegrity } from '../../src/tooling/rdrr-integrity-refresh.js';
import { createRDRRManifestFixture } from '../helpers/rdrr-manifest-fixture.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const readLocal = (id) => fs.readFileSync(path.join(root, 'models', 'local', id, 'manifest.json'), 'utf8');
const attentionOf = (text) => JSON.parse(text).inference.attention;

/** The same manifest text with its attention section replaced. */
function withAttention(text, change) {
  const manifest = JSON.parse(text);
  const { slidingWindow, slidingWindowSides, window, ...rest } = manifest.inference.attention;
  manifest.inference.attention = { ...rest, ...change };
  return JSON.stringify(manifest);
}

// Both spellings resolve to the same manifest and the same model configuration.
registerPipeline('window-probe', async (manifest) => manifest);
const cases = [
  ['gemma-3-270m-it-q4k-ehf16-af32', { slidingWindow: 512 }, { size: 512, sides: 'past' }],
  ['google-embeddinggemma-300m-q4k-ehf16-af32', { slidingWindow: 257, slidingWindowSides: 'both' }, { size: 257, sides: 'both' }],
];
for (const [id, fields, window] of cases) {
  const earlier = parseManifest(withAttention(readLocal(id), fields));
  const text = withAttention(readLocal(id), { window });
  const manifest = parseManifest(text);
  assert.deepEqual(manifest, earlier, `${id}: the parsed manifests differ`);
  assert.deepEqual(parseModelConfigFromManifest(manifest), parseModelConfigFromManifest(earlier), `${id}: the configurations differ`);

  // The writer states the window once, in the new field, and what it writes reads back the same.
  const written = attentionOf(serializeManifest(earlier));
  assert.deepEqual(written.window, window);
  assert.ok(!('slidingWindow' in written) && !('slidingWindowSides' in written), `${id}: the old fields are still written`);
  assert.deepEqual(parseManifest(serializeManifest(earlier)), earlier);

  // An object that never passed the parser is validated the same way.
  assert.doesNotThrow(() => validateManifestInference(JSON.parse(text)));
  assert.deepEqual(validateManifest(writeManifestFormat(earlier)).errors, []);

  const inline = (await resolveModelSource({ manifest: JSON.parse(text) })).manifest;
  assert.deepEqual(inline.inference.attention, manifest.inference.attention);
  const received = await createPipeline({ ...JSON.parse(text), modelType: 'window-probe' });
  assert.deepEqual(received.inference.attention, manifest.inference.attention);

  // Two statements of one thing are refused, and so is a manifest that forgot the window.
  assert.throws(() => parseManifest(withAttention(text, { window, ...fields })), /window and inference\.attention\.slidingWindow state the same thing/);
  assert.throws(() => parseManifest(withAttention(text, { window, slidingWindow: null })), /state the same thing/);
  assert.throws(() => parseModelConfigFromManifest(parseManifest(withAttention(text, {}))), /attention\.slidingWindow must be explicitly set/);
}

const [causalId] = cases[0];
for (const [window, message] of [
  [null, /states slidingWindow: null instead/],
  [512, /must be \{ size, sides \}/],
  [[512, 'past'], /must be \{ size, sides \}/],
  [{ size: 512 }, /sides must be "past" or "both"; got undefined/],
  [{ size: 512, sides: 'future' }, /sides must be "past" or "both"; got "future"/],
  [{ size: 0, sides: 'past' }, /size must be a positive integer; got 0/],
  [{ size: '512', sides: 'past' }, /size must be a positive integer; got "512"/],
  [{ size: 512, sides: 'past', stride: 2 }, /unknown fields: stride/],
  [{ size: 512, sides: 'both' }, /"both" contradicts attention\.causal=true/],
]) {
  assert.throws(() => parseManifest(withAttention(readLocal(causalId), { window })), message, JSON.stringify(window));
}

// The writer refuses what the reader would refuse, before it reaches a file.
const both = createRDRRManifestFixture();
Object.assign(both.inference.attention, { slidingWindow: 512, window: { size: 512, sides: 'past' } });
assert.throws(() => serializeManifest(both), /state the same thing/);

// A later format is refused by its number, whatever it does with this field, at every way in.
const later = { ...JSON.parse(readLocal(causalId)), version: 2, modelType: 'window-probe' };
later.inference.attention = { ...later.inference.attention, slidingWindow: undefined, window: { size: 512, sides: 'past', stride: 2 } };
const refusesVersion = /has format version 2; this release of Doppler reads version 1\. A newer release may read it\./;
assert.throws(() => parseManifest(JSON.stringify(later)), refusesVersion);
assert.throws(() => validateManifestInference(later), refusesVersion);
await assert.rejects(resolveModelSource({ manifest: later }), refusesVersion);
await assert.rejects(createPipeline(later), refusesVersion);

// A model without a window keeps the field that every release reads, and nothing is copied for it.
const plain = createRDRRManifestFixture();
assert.equal(plain.inference.attention.slidingWindow, null);
assert.equal(readManifestFormat(plain), plain);
assert.equal(writeManifestFormat(plain), plain);
assert.equal(attentionOf(serializeManifest(plain)).slidingWindow, null);
assert.ok(!('window' in attentionOf(serializeManifest(plain))));
for (const other of [null, undefined, {}, { inference: null }, { inference: {} }]) {
  assert.equal(readManifestFormat(other), other);
  assert.equal(writeManifestFormat(other), other);
}

// A tool that rewrites an earlier manifest leaves the new spelling behind.
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'doppler-attention-window-'));
try {
  const bytes = Buffer.from('0123456789abcdef');
  const earlier = createRDRRManifestFixture();
  earlier.inference.attention.slidingWindow = 8;
  earlier.tensors = { weight: { shard: 0, offset: 0, size: 16, dtype: 'F16', shape: [2, 4], role: 'weight' } };
  fs.writeFileSync(path.join(work, 'shard_00000.bin'), bytes);
  fs.writeFileSync(path.join(work, 'manifest.json'), JSON.stringify(earlier));
  await refreshManifestIntegrity({ modelDir: work, blockSize: 8, skipShardCheck: true });
  const refreshed = attentionOf(fs.readFileSync(path.join(work, 'manifest.json'), 'utf8'));
  assert.deepEqual(refreshed.window, { size: 8, sides: 'past' });
  assert.equal(refreshed.slidingWindow, undefined);
} finally {
  fs.rmSync(work, { recursive: true, force: true });
}

console.log('manifest-attention-window.test: ok');
