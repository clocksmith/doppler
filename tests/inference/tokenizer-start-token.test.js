import assert from 'node:assert/strict';
import { BundledTokenizer } from '../../src/inference/tokenizers/bundled.js';

// A chat template that writes the start token itself (Llama 3, Gemma 4) gets exactly one.
const START = '<|begin_of_text|>';
const vocab = { a: 0, b: 1, Ġ: 2, '<unk>': 3 };

function createTokenizer(addBosToken) {
  const tokenizer = new BundledTokenizer({
    vocabSize: 8, bosToken: START, eosToken: '<|eot_id|>', padToken: null, unkToken: '<unk>', addBosToken, addEosToken: false,
  });
  tokenizer.load({
    model: { type: 'BPE', vocab, merges: [] },
    added_tokens: [{ id: 6, content: START, special: true }, { id: 7, content: '<|eot_id|>', special: true }],
    add_bos_token: addBosToken,
  });
  return tokenizer;
}

const adding = createTokenizer(true);
assert.deepEqual(adding.encode('ab'), [6, 0, 1], 'plain text gets the start token');
assert.deepEqual(adding.encode(`${START}ab`), [6, 0, 1], 'a template that wrote it gets no second one');
assert.deepEqual(adding.encode(`a${START}b`), [6, 0, 6, 1], 'a start token inside the text stays');
assert.deepEqual(adding.encode('<|eot_id|>a'), [6, 7, 0], 'another leading special token does not count');
assert.deepEqual(adding.encode(''), [6]);
assert.deepEqual(createTokenizer(false).encode(`${START}ab`), [6, 0, 1]);
assert.deepEqual(createTokenizer(false).encode('ab'), [0, 1]);

console.log('tokenizer-start-token.test: ok');
