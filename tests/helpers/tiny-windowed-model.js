import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { float32ToFloat16 } from '../../src/formats/float16.js';

// A five-layer model with random weights and the execution graph of Gemma 3 270M. Layer 2 is
// global, the others see `slidingWindow` tokens. `sharedLayers` last layers reuse the keys and
// values of earlier ones, which selects the mixed-geometry cache, as in Gemma 4 E2B.
const [HIDDEN, FFN, HEADS, HEAD_DIM, LAYERS, VOCAB] = [32, 64, 2, 256, 5, 64];

function randomSource(seed) {
  let state = seed;
  return () => { state = (state * 1103515245 + 12345) % 2147483648; return state / 1073741824 - 1; };
}

function tensorShapes() {
  const shapes = { 'model.embed_tokens.weight': [VOCAB, HIDDEN], 'model.norm.weight': [HIDDEN] };
  for (let layer = 0; layer < LAYERS; layer += 1) {
    const prefix = `model.layers.${layer}.`;
    for (const norm of ['input_layernorm', 'post_attention_layernorm', 'pre_feedforward_layernorm', 'post_feedforward_layernorm']) {
      shapes[`${prefix}${norm}.weight`] = [HIDDEN];
    }
    Object.assign(shapes, {
      [`${prefix}self_attn.q_norm.weight`]: [HEAD_DIM],
      [`${prefix}self_attn.k_norm.weight`]: [HEAD_DIM],
      [`${prefix}self_attn.q_proj.weight`]: [HEADS * HEAD_DIM, HIDDEN],
      [`${prefix}self_attn.k_proj.weight`]: [HEAD_DIM, HIDDEN],
      [`${prefix}self_attn.v_proj.weight`]: [HEAD_DIM, HIDDEN],
      [`${prefix}self_attn.o_proj.weight`]: [HIDDEN, HEADS * HEAD_DIM],
      [`${prefix}mlp.gate_proj.weight`]: [FFN, HIDDEN],
      [`${prefix}mlp.up_proj.weight`]: [FFN, HIDDEN],
      [`${prefix}mlp.down_proj.weight`]: [HIDDEN, FFN],
    });
  }
  return shapes;
}

/** Writes the model to a new temporary directory; the caller removes it with `remove()`. */
export async function writeTinyWindowedModel({ slidingWindow, sharedLayers = 0, maxSeqLen = 128 }) {
  const source = new URL('../../models/local/gemma-3-270m-it-q4k-ehf16-af32/manifest.json', import.meta.url);
  const manifest = JSON.parse(await fs.readFile(source, 'utf8'));
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'doppler-tiny-window-'));
  const random = randomSource(11);
  const chunks = [];
  const tensors = {};
  let offset = 0;
  for (const [name, shape] of Object.entries(tensorShapes())) {
    const isNorm = shape.length === 1;
    const values = Uint16Array.from({ length: shape.reduce((a, b) => a * b, 1) }, () => float32ToFloat16(random() * (isNorm ? 0.1 : 0.5)));
    const layer = name.match(/layers\.(\d+)\./)?.[1];
    tensors[name] = {
      shard: 0, offset, size: values.byteLength, shape, dtype: 'F16',
      role: name.includes('embed') ? 'embedding' : isNorm ? 'norm' : 'matmul',
      group: layer ? `layer.${layer}` : name.includes('embed') ? 'embed' : 'head',
    };
    chunks.push(Buffer.from(values.buffer));
    offset += values.byteLength;
  }
  const shard = Buffer.concat(chunks);
  const groups = {};
  for (const [name, tensor] of Object.entries(tensors)) {
    (groups[tensor.group] ??= { type: tensor.group.split('.')[0], version: '1.0.0', shards: [0], tensors: [] }).tensors.push(name);
  }
  const hash = createHash('sha256').update(shard).digest('hex');
  for (const group of Object.values(groups)) group.hash = hash;
  delete manifest.artifactIdentity;
  Object.assign(manifest, {
    modelId: `tiny-window-${slidingWindow}-shared-${sharedLayers}`,
    quantization: 'F16',
    quantizationInfo: { weights: 'f16', embeddings: 'f16', compute: 'f32', layout: 'row', variantTag: 'f16-af32' },
    eos_token_id: 1,
    shards: [{ index: 0, filename: 'shard_00000.bin', size: shard.length, offset: 0, hash }],
    totalSize: shard.length,
    tensorCount: Object.keys(tensors).length,
    tensors,
    groups,
    tokenizer: { type: 'bundled', file: 'tokenizer.json', vocabSize: VOCAB, addBosToken: false },
  });
  delete manifest.tensorsFile;
  Object.assign(manifest.architecture, {
    numLayers: LAYERS, hiddenSize: HIDDEN, intermediateSize: FFN, numAttentionHeads: HEADS,
    numKeyValueHeads: 1, headDim: HEAD_DIM, vocabSize: VOCAB, maxSeqLen, numKvSharedLayers: sharedLayers,
  });
  Object.assign(manifest.inference.layerPattern, { type: 'every_n', period: 3, offset: 2 });
  manifest.inference.attention.slidingWindow = slidingWindow;
  manifest.inference.session.kvcache.maxSeqLen = maxSeqLen;
  const vocab = Object.fromEntries(Array.from({ length: VOCAB }, (_, id) => [id === 0 ? '<pad>' : id === 1 ? '<eos>' : id === 2 ? '<bos>' : `t${id}`, id]));
  await fs.writeFile(path.join(directory, 'shard_00000.bin'), shard);
  await fs.writeFile(path.join(directory, 'manifest.json'), JSON.stringify(manifest));
  await fs.writeFile(path.join(directory, 'tokenizer.json'), JSON.stringify({ version: '1.0', added_tokens: [], model: { type: 'BPE', vocab, merges: [] } }));
  return { directory, vocabSize: VOCAB, remove: () => fs.rm(directory, { recursive: true, force: true }) };
}
