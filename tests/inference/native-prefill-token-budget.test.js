import assert from 'node:assert/strict';
import { resolvePrefillTokenChunkSize, resolvePrefillWorkChunk, shouldDisablePrefillCommandBatching } from "../../src/inference/pipelines/text/generator/prefill/prefill-policy.js";
import { _prefillInputIdsToHidden, _prefillInputIdsToLogits } from "../../src/inference/pipelines/text/generator/prefill/prefill-runtime.js";

const state = { runtimeConfig: { inference: { session: { prefillTokenChunkSize: 256 } } },
  modelConfig: { sessionSettings: { prefillTokenChunkSize: null } } };
assert.equal(resolvePrefillTokenChunkSize(state, 2287), 256,
  'an explicit runtime token budget overrides manifest-disabled chunking');
assert.equal(shouldDisablePrefillCommandBatching(state, {}, null, { startPos: 256, returnHidden: false }), true,
  'a chunk continuing the sequence bypasses command batching');
assert.equal(shouldDisablePrefillCommandBatching(state, {}, null, { startPos: 0, returnHidden: false }), false,
  'a prompt within one 256-token chunk is one direct call and keeps command batching');
const run = async (policy, count) => {
  const calls = [];
  let position = 0;
  const context = {
    _state: { currentSeqLen: 0 },
    _resolvePrefillTokenChunkSize: ids => resolvePrefillTokenChunkSize(policy, ids.length),
    _prefillToHidden: async ids => { calls.push({ kind: 'hidden', start: position, length: ids.length }); return ids.length; },
    _commitPrefillHiddenChunk: async length => { position += length; },
    _prefill: async ids => { calls.push({ kind: 'logits', start: position, length: ids.length }); return 'final-logits'; },
  };
  assert.equal(await _prefillInputIdsToLogits.call(context, Array.from({ length: count }, (_, i) => i), {}), 'final-logits');
  assert.equal(calls.reduce((sum, call) => sum + call.length, 0), count);
  return calls;
};
const chunked = await run(state, 2287);
assert.deepEqual(chunked.map(call => call.length), [256, 256, 256, 256, 256, 256, 256, 256, 239]);
assert.deepEqual(chunked.map(call => call.start), [0, 256, 512, 768, 1024, 1280, 1536, 1792, 2048]);
assert.equal(chunked.at(-1).kind, 'logits');
for (const count of [1, 28, 255, 256, 257]) {
  const calls = await run(state, count);
  assert.ok(calls.every(call => call.length <= 256));
}
const historical = { runtimeConfig: { inference: { session: { prefillTokenChunkSize: null } } },
  modelConfig: { sessionSettings: { prefillTokenChunkSize: null } } };
assert.equal(resolvePrefillTokenChunkSize(historical, 2287), null);
assert.deepEqual(await run(historical, 2287), [{ kind: 'logits', start: 0, length: 2287 }]);
// prefillKVOnly's hidden-state variant runs the same chunks and ends in _prefillToHidden.
{
  const calls = [];
  let position = 0;
  const context = {
    _state: { currentSeqLen: 0 },
    _resolvePrefillTokenChunkSize: ids => resolvePrefillTokenChunkSize(state, ids.length),
    _prefillToHidden: async ids => { calls.push({ start: position, length: ids.length }); return ids.length; },
    _commitPrefillHiddenChunk: async length => { position += length; },
    _prefill: async () => { throw new Error('the hidden variant must not compute logits'); },
  };
  assert.equal(await _prefillInputIdsToHidden.call(context, Array.from({ length: 2287 }, (_, i) => i), {}), 239);
  assert.deepEqual(calls.map(call => call.start), chunked.map(call => call.start));
  assert.deepEqual(calls.map(call => call.length), chunked.map(call => call.length));
}
// prefillChunkWork: chunks shrink with the position, so that none reads more keys than the budget.
{
  const planned = (work, count, { from = 0, opts, tokenChunk = null, policy = null } = {}) => {
    const planner = { currentSeqLen: from, prefillSchedulingPolicy: policy,
      runtimeConfig: { inference: { session: { prefillTokenChunkSize: tokenChunk, prefillChunkWork: work } } }, modelConfig: {} };
    const chunks = [];
    for (let rest = count; rest > 0; rest -= chunks.at(-1), planner.currentSeqLen += chunks.at(-1)) {
      chunks.push(resolvePrefillWorkChunk(planner, rest, opts) ?? rest);
    }
    return chunks;
  };
  assert.deepEqual(planned(2e6, 2000), [2000], 'a prompt within the budget is one piece');
  assert.deepEqual(planned(2e6, 4000), [2000, 828, 635, 505, 32]);
  assert.deepEqual(planned(2e6, 300, { from: 4096 }), [300], 'a short follow-up is one piece');
  assert.deepEqual(planned(2e6, 1000, { from: 4096 }), [462, 419, 119], 'a long one is split by the same law');
  assert.deepEqual(planned(2e6, 2001), [1969, 32], 'the last chunk keeps 32 rows');
  assert.deepEqual(planned(2e6, 2010, { opts: { _trailingLogitRows: 40 } }), [1970, 40], 'and every row whose logits are asked for');
  assert.deepEqual(planned(1, 100), [32, 32, 36], 'a budget too small for 32 rows still gets them');
  assert.deepEqual(planned(1, 63), [63], 'too short for two chunks of 32');
  assert.deepEqual(planned(null, 8000), [8000]);
  assert.deepEqual(planned(2e6, 4000, { tokenChunk: 5000 }), [4000], 'a token chunk size stands');
  assert.deepEqual(planned(2e6, 4000, { policy: { tokenChunkSize: 64 } }), [4000], 'also one of a scheduling policy');
  for (const field of ['embeddingOverrides', 'embeddingInputSpan', 'multimodalBidirectionalSpan']) {
    assert.deepEqual(planned(2e6, 4000, { opts: { [field]: {} } }), [4000], `${field}: placed by its offset in the whole prompt`);
  }
  assert.deepEqual(planned(8192 ** 2 / 2, 8192), [8192], 'half the square of the length reads it in one piece');
  assert.deepEqual(planned(1e9, 8192), [8192], 'the number that docs/config.md names for one piece');
  // The small budget that docs/config.md offers, by the layer times of the slowest GPU measured: 1,618 ms per
  // million keys and 399 per 1,000 rows. No layer passes 0.9 s, whatever is left for the last chunk.
  for (let count = 1; count <= 8192; count += count < 7000 ? 97 : 1) {
    let at = 0;
    for (const chunk of planned(350_000, count)) {
      const ms = 1618 * chunk * (at + chunk / 2) / 1e6 + 0.399 * chunk;
      assert.ok(ms <= 900, `${count} tokens: ${chunk} at ${at} take ${ms} ms`);
      at += chunk;
    }
  }
  let position = 0;
  for (const chunk of planned(2e6, 8192)) {
    assert.ok(chunk >= 32 && chunk * (position + chunk / 2) <= 2e6, `${chunk} tokens at ${position}`);
    position += chunk;
  }
  assert.equal(position, 8192);
  assert.equal(shouldDisablePrefillCommandBatching({ currentSeqLen: 2000, runtimeConfig: { inference: { session: { prefillTokenChunkSize: null, prefillChunkWork: 2e6 } } } },
    {}, null, { startPos: 2000, returnHidden: true }), false, 'its chunks keep command batching');
}
console.log(JSON.stringify({ status: 'passed', scope: 'CPU production planner geometry only; not GPU/full model',
  historical: { tokenChunk: null, invocationLengths: [2287] }, declaredCandidate: { tokenChunk: 256, invocationLengths: chunked.map(call => call.length) } }));
