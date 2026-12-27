// A load without settings takes the KV-cache number format from the model's manifest. The
// library's default used to win, and EmbeddingGemma's kernels refuse that format.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { resetRuntimeConfig, setRuntimeConfig } from '../../src/config/runtime.js';
import { DEFAULT_KVCACHE_CONFIG } from '../../src/config/schema/execution/kvcache.schema.js';
import { parseManifest } from '../../src/formats/rdrr/parsing.js';
import { capableDevice, resolveLoadedInference } from '../helpers/resolve-loaded-inference.js';

const EMBEDDING = 'google-embeddinggemma-300m-q4k-ehf16-af32';
const manifest = (id) => parseManifest(fs.readFileSync(`models/local/${id}/manifest.json`, 'utf8'));
// null: the caller passes no configuration at all.
const format = async (id, runtimeConfig = null) => (await resolveLoadedInference(manifest(id), runtimeConfig, capableDevice)).session.kvcache.kvDtype;
const setFormat = (kvDtype) => ({ inference: { session: { kvcache: { kvDtype } } } });

try {
  resetRuntimeConfig();
  assert.equal(manifest(EMBEDDING).inference.session.kvcache.kvDtype, 'f32');
  assert.equal(DEFAULT_KVCACHE_CONFIG.kvDtype, 'f16');
  assert.equal(await format(EMBEDDING), 'f32');
  assert.equal(await format(EMBEDDING, {}), 'f32');
  assert.equal(await format('qwen-3-5-0-8b-q4k-ehaf16'), 'f16');
  assert.equal(await format('qwen-3-5-0-8b-q4k-ehaf16', {}), 'f16');

  // A caller's own choice still wins, and a wrong one is refused by name.
  await assert.rejects(format(EMBEDDING, setFormat('f16')), /requires activationDtype="f32" and kvcache\.kvDtype="f32"/);
  // On this path a global f16 cannot be told from the default, so the manifest decides there too.
  setRuntimeConfig(setFormat('f16'));
  assert.equal(await format(EMBEDDING), 'f32');
} finally {
  resetRuntimeConfig();
}
console.log('plain-load-cache-format.test: ok');
