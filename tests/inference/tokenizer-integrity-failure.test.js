import assert from 'node:assert/strict';

const { resolveBridgeSourceRuntimeBundle } = await import('../../src/client/model-host/source-loading.js');
const { createHttpArtifactStorageContext } = await import('../../src/storage/artifact-storage-context.js');
const { initTokenizer } = await import('../../src/inference/pipelines/text/init.js');

const encode = value => new TextEncoder().encode(JSON.stringify(value));

function safetensors() {
  const header = encode({
    'model.embed_tokens.weight': { dtype: 'F16', shape: [2, 2], data_offsets: [0, 8] },
    'model.layers.0.self_attn.q_proj.weight': { dtype: 'BF16', shape: [2, 2], data_offsets: [8, 16] },
  });
  const out = new Uint8Array(8 + header.byteLength + 16);
  new DataView(out.buffer).setBigUint64(0, BigInt(header.byteLength), true);
  out.set(header, 8);
  out.set(Uint8Array.from({ length: 16 }, (_, index) => index), 8 + header.byteLength);
  return out;
}

const tokenizer = hello => ({ model: { type: 'BPE', vocab: { hello, '<eos>': 1, '<unk>': hello === 0 ? 2 : 0 },
  merges: [], unk_token: '<unk>' }, added_tokens: [] });
const root = '/model-root';
const files = new Map([
  [`${root}/config.json`, encode({ architectures: ['Gemma3ForCausalLM'], model_type: 'gemma3_text', num_hidden_layers: 1,
    hidden_size: 2, num_attention_heads: 1, num_key_value_heads: 1, head_dim: 2, intermediate_size: 4, vocab_size: 3,
    max_position_embeddings: 8, rms_norm_eps: 1e-6, eos_token_id: 1 })],
  [`${root}/model.safetensors`, safetensors()],
  [`${root}/tokenizer.json`, encode(tokenizer(0))],
]);
const bridgeClient = {
  async list() {
    return [...files.keys()].map(key => ({ name: key.slice(root.length + 1), isDir: false, size: files.get(key).byteLength }));
  },
  async read(path, offset, length) { return files.get(path).slice(offset, Math.min(files.get(path).byteLength, offset + length)); },
};

// The model records the digest of the tokenizer it was built from.
const { model } = await resolveBridgeSourceRuntimeBundle({ bridgeClient, localPath: root,
  modelId: 'tokenizer-integrity-failure-test', verifyHashes: true });

// The origin then serves a different tokenizer under the same name.
const baseUrl = 'https://models.invalid/tokenizer-integrity-failure-test';
const served = new Map([...files].map(([key, bytes]) => [`${baseUrl}/${key.slice(root.length + 1)}`, bytes]));
served.set(`${baseUrl}/tokenizer.json`, encode(tokenizer(2)));
const fetched = [];
const savedFetch = globalThis.fetch;
globalThis.fetch = async (url) => {
  fetched.push(String(url));
  const bytes = served.get(String(url));
  return bytes ? new Response(bytes, { status: 200 }) : new Response('', { status: 404 });
};
try {
  const storageContext = createHttpArtifactStorageContext(baseUrl, model);
  await assert.rejects(storageContext.loadTokenizerJson(), { code: 'hash-mismatch' });
  fetched.length = 0;
  await assert.rejects(initTokenizer(model, { baseUrl, storageContext }), /Tokenizer asset hash mismatch/);
  // One read, by the checking loader; no second, unchecked fetch of the same file.
  assert.deepEqual(fetched, [`${baseUrl}/tokenizer.json`]);
} finally {
  globalThis.fetch = savedFetch;
}

console.log('tokenizer-integrity-failure.test: ok');
