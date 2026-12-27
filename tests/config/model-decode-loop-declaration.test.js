// Doppler batches Gemma 3 270M by itself, although its published manifest asks for one token at a time.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { parseManifest } from '../../src/formats/rdrr/parsing.js';
import { listModelSessionDeclarations, getModelSessionDeclaration } from '../../src/config/model-session-declarations.js';
import { resolveLoadedInference } from '../helpers/resolve-loaded-inference.js';

const GEMMA = 'gemma-3-270m-it-q4k-ehf16-af32';
const manifest = parseManifest(readFileSync(`models/local/${GEMMA}/manifest.json`, 'utf8'));
const withLoop = (decodeLoop, fields = {}) => ({ ...manifest, ...fields, inference: { ...manifest.inference,
  session: { ...manifest.inference.session, decodeLoop: { ...manifest.inference.session.decodeLoop, ...decodeLoop } } } });
const loop = async (model, runtimeConfig) => {
  const { session, batching } = await resolveLoadedInference(model, runtimeConfig);
  assert.equal(batching.batchSize, session.decodeLoop.batchSize);
  assert.equal(batching.readbackInterval, session.decodeLoop.readbackInterval);
  return [batching.batchSize, batching.readbackInterval];
};
const user = (decodeLoop) => ({ inference: { session: { decodeLoop } } });

assert.deepEqual(listModelSessionDeclarations().filter((id) => getModelSessionDeclaration(id).decodeLoop), [GEMMA]);
assert.deepEqual(await loop(manifest), [4, 2]);
// The caller's values win, also one at a time and also when they equal the published ones.
assert.deepEqual(await loop(manifest, user({ batchSize: 1, readbackInterval: 1 })), [1, 1]);
assert.deepEqual(await loop(manifest, user({ readbackInterval: 8 })), [4, 8]);
// A manifest published with other values, and any other model, keeps its own.
assert.deepEqual(await loop(withLoop({ batchSize: 2 })), [2, 1]);
assert.deepEqual(await loop(withLoop({ readbackInterval: 4 })), [1, 4]);
assert.deepEqual(await loop(withLoop({}, { modelId: 'gemma-3-1b-it-q4k-ehf16-af32' })), [1, 1]);
console.log('model-decode-loop-declaration.test: ok');
