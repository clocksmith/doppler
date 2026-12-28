#!/usr/bin/env node
// Fails when the published manifest of a model that load() offers by name, or that the catalog
// calls verified, would be refused before the tokenizer or has wrong weight digests. Digests that
// cannot be compared fail a by-name model and are listed for the others. Needs the network; opens
// no GPU device and downloads no weights, so it does not show that a model answers well.
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import process from 'node:process';
import { buildQuickstartModelBaseUrl, listQuickstartModels, resolveQuickstartModel } from '../src/client/doppler-registry.js';
import { resolveManifestArtifactSource } from '../src/client/runtime/model-source.js';
import { findLoadRefusals } from '../tests/helpers/resolve-loaded-inference.js';

// The hub lists SHA-256 only. A model whose manifest uses another algorithm fails unless it is
// named here with the SHA-256 of that manifest, after its digests were computed from its weights.
const DIGESTS_COMPARED_BY_HAND = new Map([
  ['gemma-3-1b-it-q4k-ehf16-af32', 'a129d6af7b71205e23c9251bda175feea81788d9731c10d90a70a4eaf5cbed91'],
  ['qwen-3-5-0-8b-text-q4k-af32', 'a42cfea31d6974b2ead8a97d6a4dfd13c7eaeab35aa6480d2d9d8418d91637f2'],
]);

async function get(url) {
  const response = await fetch(url, { signal: AbortSignal.timeout(60000) });
  if (!response.ok) throw Object.assign(new Error(`HTTP ${response.status}: ${url}`), { status: response.status });
  return response;
}

// The hub lists the SHA-256 of each weight file, so equal algorithms compare without a download.
async function checkDigests(manifest, { repoId, revision, path: folder }) {
  if (manifest.hashAlgorithm !== 'sha256') return { unchecked: true, note: `weight digests NOT CHECKED: the hub lists no ${manifest.hashAlgorithm}` };
  const listed = new Map();
  let url = `https://huggingface.co/api/models/${repoId}/tree/${revision}/${folder}`;
  while (url) {
    const page = await get(url);
    for (const file of await page.json()) listed.set(file.path.slice(folder.length + 1), file.lfs?.oid);
    url = page.headers.get('link')?.match(/<([^>]+)>;\s*rel="next"/)?.[1];
  }
  const wrong = manifest.shards.filter((shard) => (
    listed.get(shard.filename) !== shard.hash.replace(/^sha256:/, '')
  ));
  return wrong.length > 0
    ? { error: `${wrong.length} of ${manifest.shards.length} weight digests differ from the hub's` }
    : { note: `${manifest.shards.length} weight digests equal the hub's` };
}

let failed = 0;
const unchecked = [];
const unpublished = [];
const byName = new Set((await listQuickstartModels()).map((model) => model.modelId));
const catalog = JSON.parse(await readFile(new URL('../models/catalog.json', import.meta.url), 'utf8'));
const verified = new Map(catalog.models
  .filter((model) => model.lifecycle.status.tested === 'verified' && !byName.has(model.modelId))
  .map((model) => [model.modelId, { ...model, hf: { ...model.hf, revision: model.hf?.revision ?? 'main' } }]));
for (const modelId of [...byName, ...verified.keys()]) {
  const errors = [];
  let note = '';
  if (verified.has(modelId) && !verified.get(modelId).hf.repoId) {
    unpublished.push(modelId);
    continue;
  }
  try {
    const entry = verified.get(modelId) ?? await resolveQuickstartModel(modelId);
    const url = entry.hostedSource?.manifestUrl ?? `${buildQuickstartModelBaseUrl(entry)}/manifest.json`;
    const text = await (await get(url)).text();
    const expected = entry.hostedSource?.expectedManifestHash;
    const hash = createHash('sha256').update(text).digest('hex');
    if (expected && hash !== expected) {
      errors.push('the published manifest is not the pinned one');
    }
    errors.push(...await findLoadRefusals(text));
    const manifest = JSON.parse(text);
    const weights = { ...(entry.hostedSource?.weights ?? entry.hf) };
    if (manifest.weightsRef) {
      await resolveManifestArtifactSource({ baseUrl: path.posix.dirname(url) }, { manifest, text });
      weights.path = path.posix.join(weights.path, manifest.weightsRef.artifactRoot);
    }
    const digests = await checkDigests(manifest, weights);
    if (digests.error) errors.push(digests.error);
    if (digests.unchecked) unchecked.push(modelId);
    if (digests.unchecked && byName.has(modelId) && DIGESTS_COMPARED_BY_HAND.get(modelId) !== hash) errors.push(digests.note);
    note = digests.note ?? '';
  } catch (error) {
    if (error.status === 404 && verified.get(modelId)?.lifecycle.availability.hf === false) {
      unpublished.push(modelId);
      continue;
    }
    errors.push(`not checked: ${error.message}`);
  }
  if (errors.length > 0) failed += 1;
  console.log(errors.length > 0 ? `REFUSED ${modelId}\n  ${errors.join('\n  ')}` : `ok      ${modelId} (${note})`);
}
if (unchecked.length > 0) console.log(`Weight digests NOT CHECKED: ${unchecked.join(', ')}`);
if (unpublished.length > 0) console.log(`Verified, not published and NOT CHECKED: ${unpublished.join(', ')}`);
if (byName.size === 0) {
  console.error('The by-name list is empty.');
  process.exitCode = 1;
}
if (failed > 0) {
  console.error(`${failed} model(s) failed the check of their published copy.`);
  process.exitCode = 1;
}
