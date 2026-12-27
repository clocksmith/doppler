#!/usr/bin/env node
// Fails when the published manifest of a model that load() offers by name would be refused before
// the tokenizer, or when its weight digests are wrong or cannot be compared. Needs the network;
// opens no GPU device and downloads no weights, so it does not show that a model answers well.
import { createHash } from 'node:crypto';
import process from 'node:process';
import { buildQuickstartModelBaseUrl, listQuickstartModels, resolveQuickstartModel } from '../src/client/doppler-registry.js';
import { findLoadRefusals } from '../tests/helpers/resolve-loaded-inference.js';

// The hub lists SHA-256 only. A model whose manifest uses another algorithm fails unless it is
// named here with the SHA-256 of that manifest, after its digests were computed from its weights.
const DIGESTS_COMPARED_BY_HAND = new Map([
  ['qwen-3-5-0-8b-text-q4k-af32', 'a42cfea31d6974b2ead8a97d6a4dfd13c7eaeab35aa6480d2d9d8418d91637f2'],
]);

async function get(url) {
  const response = await fetch(url, { signal: AbortSignal.timeout(60000) });
  if (!response.ok) throw new Error(`HTTP ${response.status}: ${url}`);
  return response;
}

// The hub lists the SHA-256 of each weight file, so equal algorithms compare without a download.
async function checkDigests(manifest, { repoId, revision, path }) {
  if (manifest.hashAlgorithm !== 'sha256') return { unchecked: true, note: `weight digests NOT CHECKED: the hub lists no ${manifest.hashAlgorithm}` };
  const listed = new Map();
  let url = `https://huggingface.co/api/models/${repoId}/tree/${revision}/${path}`;
  while (url) {
    const page = await get(url);
    for (const file of await page.json()) listed.set(file.path.slice(path.length + 1), file.lfs?.oid);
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
let checked = 0;
const unchecked = [];
for (const { modelId } of await listQuickstartModels()) {
  const errors = [];
  let note = '';
  try {
    const entry = await resolveQuickstartModel(modelId);
    const url = entry.hostedSource?.manifestUrl ?? `${buildQuickstartModelBaseUrl(entry)}/manifest.json`;
    const text = await (await get(url)).text();
    const expected = entry.hostedSource?.expectedManifestHash;
    const hash = createHash('sha256').update(text).digest('hex');
    if (expected && hash !== expected) {
      errors.push('the published manifest is not the pinned one');
    }
    errors.push(...await findLoadRefusals(text));
    const digests = await checkDigests(JSON.parse(text), entry.hostedSource?.weights ?? entry.hf);
    if (digests.error) errors.push(digests.error);
    if (digests.unchecked) unchecked.push(modelId);
    if (digests.unchecked && DIGESTS_COMPARED_BY_HAND.get(modelId) !== hash) errors.push(digests.note);
    note = digests.note ?? '';
  } catch (error) {
    errors.push(`not checked: ${error.message}`);
  }
  checked += 1;
  if (errors.length > 0) failed += 1;
  console.log(errors.length > 0 ? `REFUSED ${modelId}\n  ${errors.join('\n  ')}` : `ok      ${modelId} (${note})`);
}
if (unchecked.length > 0) console.log(`Weight digests NOT CHECKED: ${unchecked.join(', ')}`);
if (checked === 0) {
  console.error('The by-name list is empty: nothing was checked.');
  process.exitCode = 1;
}
if (failed > 0) {
  console.error(`${failed} model(s) offered by name failed the check of their published copy.`);
  process.exitCode = 1;
}
