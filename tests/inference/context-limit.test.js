import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { GENERATION_CONTRACT } from '../../src/config/generation-contract.js';
import { assertPromptFitsContext, resolveContextLength } from '../../src/inference/pipelines/text/generator/prefill/prefill-policy.js';

// A session holds the shortest of the model's length, the configured cache and the cache it has.
const state = (model, configured, cache, currentSeqLen = 0) => ({
  currentSeqLen,
  modelConfig: { maxSeqLen: model },
  runtimeConfig: { inference: { session: { kvcache: { maxSeqLen: configured } } } },
  kvCache: { maxSeqLen: cache },
});
assert.equal(resolveContextLength(state(32768, 4096, 4096)), 4096);
assert.equal(resolveContextLength(state(2048, 4096, 4096)), 2048);
assert.equal(resolveContextLength(state(32768, 8192, 4096)), 4096);
assert.equal(resolveContextLength(/** @type {any} */ ({})), Infinity);

assert.doesNotThrow(() => assertPromptFitsContext(state(32768, 4096, 4096), 4096));
assert.throws(() => assertPromptFitsContext(state(32768, 4096, 4096), 4097), {
  code: 'DOPPLER_PROMPT_TOO_LONG', promptTokens: 4097, contextTokens: 4096,
  message: '[DOPPLER_PROMPT_TOO_LONG] The prompt has 4097 tokens and this session holds 4096. The model allows 32768: '
    + 'set runtimeConfig.inference.session.kvcache.maxSeqLen, which takes more memory.',
});
// What the session already holds counts, and a full model has no setting to offer.
assert.throws(() => assertPromptFitsContext(state(2048, 4096, 4096, 2000), 49),
  { promptTokens: 2049, contextTokens: 2048, message: '[DOPPLER_PROMPT_TOO_LONG] The prompt has 2049 tokens and this session holds 2048.' });
// The public list of reasons, its type and the canonical list, which knows one more.
const contract = JSON.parse(await fs.readFile(new URL('../../src/config/generation-contract.json', import.meta.url), 'utf8'));
const declared = await fs.readFile(new URL('../../src/config/generation-contract.d.ts', import.meta.url), 'utf8');
const type = declared.match(/^export type GenerationStoppingReason = (.*);$/m)[1].split(' | ').map((name) => JSON.parse(name));
assert.deepEqual(type, contract.stoppingReasons);
assert.deepEqual(GENERATION_CONTRACT.stoppingReasons, contract.stoppingReasons);
assert.ok(contract.stoppingReasons.includes('context-limit'));
assert.deepEqual(contract.canonical.stopReasons.filter((name) => !contract.stoppingReasons.includes(name)), ['tool-boundary']);
assert.deepEqual(contract.stoppingReasons.filter((name) => !contract.canonical.stopReasons.includes(name)), []);
console.log('context-limit: ok');
