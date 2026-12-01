import assert from 'node:assert/strict';

import { BundledTokenizer } from '../../src/inference/tokenizers/bundled.js';
import { SentencePieceTokenizer } from '../../src/inference/tokenizers/sentencepiece.js';

const BYTE_BASE = 4;
const hexToken = (byte) => `<0x${byte.toString(16).toUpperCase().padStart(2, '0')}>`;
const BYTES = Array.from({ length: 256 }, (_, byte) => ({ piece: hexToken(byte), score: -20, type: 6 }));
const SPECIALS = ['<pad>', '<eos>', '<bos>', '<unk>'].map((piece) => ({ piece, score: 0, type: 3 }));
const WORDS = ['▁', 'a', 'b', '▁a'].map((piece, index) => ({ piece, score: -1 - index, type: 1 }));
const PIECES = [...SPECIALS, ...BYTES, ...WORDS];
const idOf = new Map(PIECES.map(({ piece }, id) => [piece, id]));
const byteIds = (bytes) => [...bytes].map((byte) => BYTE_BASE + byte);
const utf8Ids = (text) => byteIds(new TextEncoder().encode(text));
const config = {
  vocabSize: 0, deferSpecialTokens: true, specialTokens: { pad: 0, eos: 1, bos: 2, unk: 3 },
  addBosToken: false, addEosToken: false,
};

function varint(value) {
  const out = [];
  do {
    out.push(value > 0x7f ? (value & 0x7f) | 0x80 : value);
    value >>>= 7;
  } while (value);
  return out;
}

// Field 3 is the standard ModelProto piece list, field 1 the LiteRT compact list.
function sentencePieceModel(field) {
  const out = [];
  for (const { piece, score, type } of PIECES) {
    const text = new TextEncoder().encode(piece);
    const scoreBytes = new Uint8Array(new Float32Array([score]).buffer);
    const payload = [0x0a, ...varint(text.length), ...text, 0x15, ...scoreBytes, 0x18, type];
    out.push((field << 3) | 2, ...varint(payload.length), ...payload);
  }
  return Uint8Array.from(out).buffer;
}

async function sentencePiece(field) {
  const tokenizer = new SentencePieceTokenizer(config);
  await tokenizer.load(sentencePieceModel(field));
  return tokenizer;
}

function bundled(type) {
  const tokenizer = new BundledTokenizer(config);
  const model = type === 'Unigram'
    ? { type, vocab: PIECES.map(({ piece, score }) => [piece, score]), unk_id: 3 }
    : { type, vocab: Object.fromEntries(idOf), merges: [], byte_fallback: true, unk_token: '<unk>' };
  tokenizer.load({ model, added_tokens: SPECIALS.map(({ piece }, id) => ({ id, content: piece, special: true })) });
  return tokenizer;
}

const tokenizers = {
  'sentencepiece/unigram': await sentencePiece(3),
  'sentencepiece/litert-bpe': await sentencePiece(1),
  'bundled/unigram': bundled('Unigram'),
  'bundled/bpe': bundled('BPE'),
};

for (const [name, tokenizer] of Object.entries(tokenizers)) {
  const decode = (ids) => tokenizer.decode(ids, true, false);
  for (const text of ['é', '\u{1D11E}', 'Az 09~', '🧑🏽‍💻 café']) {
    assert.equal(decode(utf8Ids(text)), text, `${name} decodes the bytes of ${text}`);
  }
  assert.equal(
    decode([idOf.get('▁a'), ...utf8Ids('é'), idOf.get('b'), ...utf8Ids('\u{1D11E}'), idOf.get('▁'), idOf.get('a')]),
    ' aéb\u{1D11E} a', `${name} decodes byte runs between pieces`
  );
  for (const [bytes, text] of [
    [[0xc3], '�'],
    [[0xc3, 0x28], '�('],
    [[0xff, 0x41], '�A'],
    [[0xf0, 0x9d, 0x84], '�'],
    [[0xa9, 0xc3, 0xa9], '�é'],
  ]) {
    assert.equal(decode(byteIds(bytes)), text, `${name} decodes invalid bytes ${bytes}`);
  }
  // A piece ends the byte run, so a character split by one is not rejoined.
  assert.equal(decode([...byteIds([0xc3]), idOf.get('a'), ...byteIds([0xa9])]), '�a�', `${name} split run`);
}

// Encoding falls back per code point: no surrogate half is ever encoded alone.
for (const [name, tokenizer] of Object.entries(tokenizers)) {
  for (const text of ['é', '\u{1D11E}', '9~', 'é\u{1D11E}9\u{1F30D}é']) {
    const ids = tokenizer.encode(text).filter((id) => id !== idOf.get('▁'));
    assert.deepEqual(ids, utf8Ids(text), `${name} encodes ${text}`);
    assert.equal(tokenizer.decode(tokenizer.encode(text)), text, `${name} round-trips ${text}`);
  }
  assert.deepEqual(
    tokenizer.encode('b\u{1D11E}b').filter((id) => id !== idOf.get('▁')),
    [idOf.get('b'), ...utf8Ids('\u{1D11E}'), idOf.get('b')], `${name} mixes pieces and bytes`
  );
  // A lone surrogate has no UTF-8 form and stays one replacement character.
  assert.deepEqual(
    tokenizer.encode('b\ud834b').filter((id) => id !== idOf.get('▁')),
    [idOf.get('b'), ...byteIds([0xef, 0xbf, 0xbd]), idOf.get('b')], `${name} lone surrogate`
  );
}

// Only the bundled tokenizer streams; it must agree with the whole-sequence decode.
for (const name of ['bundled/unigram', 'bundled/bpe']) {
  for (const text of ['é', '\u{1D11E}', 'Az 09~']) {
    const decoder = tokenizers[name].createIncrementalDecoder();
    const ids = [...utf8Ids(text), 0xc3 + BYTE_BASE];
    const streamed = ids.map((id) => decoder.push(id)).join('') + decoder.finish();
    assert.equal(streamed, tokenizers[name].decode(ids, true, false), `${name} streams ${text}`);
  }
}

console.log('tokenizer-byte-fallback.test: ok');
