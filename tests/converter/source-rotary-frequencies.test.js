import assert from 'node:assert/strict';
import { applySourceRotaryFrequencies, readSourceRotaryFrequencies } from '../../src/converter/source-rotary-frequencies.js';
import { createConverterConfig } from "../../src/config/schema/manifest/converter.schema.js";

const values = [1, 0.464111328125, 0.2154541015625];
const bytes = Float32Array.from(values).buffer;
const tensors = [0, 1].map((layer) => ({
  name: `layer.${layer}.inv_freq`, dtype: 'F32', shape: [values.length],
  offset: layer * bytes.byteLength, size: bytes.byteLength,
}));
const policy = { match: '^layer\\.\\d+\\.inv_freq$', expectedMatches: tensors.length };
assert.deepEqual(createConverterConfig({ sourceRotaryFrequencies: policy }).sourceRotaryFrequencies, policy);
assert.deepEqual(await readSourceRotaryFrequencies(tensors, policy, async () => bytes), values);
assert.equal(await readSourceRotaryFrequencies(tensors, null, () => assert.fail('Unexpected source read')), null);
await assert.rejects(() => readSourceRotaryFrequencies(tensors, { ...policy, expectedMatches: 3 }, async () => bytes), /matched 2 tensors/);
await assert.rejects(() => readSourceRotaryFrequencies(tensors, policy,
  async (tensor) => tensor.offset === 0 ? bytes : Float32Array.from([1, 0.5, 0.25]).buffer), /differ across layers/);
await assert.rejects(() => readSourceRotaryFrequencies(tensors, policy, async () => bytes.slice(4)), /byte length mismatch/);
await assert.rejects(() => readSourceRotaryFrequencies(tensors, policy,
  async () => Float32Array.from([1, NaN, 0.25]).buffer), /invalid values/);
await assert.rejects(() => readSourceRotaryFrequencies([{ ...tensors[0], dtype: 'F16' }],
  { ...policy, expectedMatches: 1 }, async () => bytes), /contiguous f32 vector/);

// The converter writes stored or Llama 3 frequencies into the recipe, and leaves other models alone.
const read = async () => bytes;
const llama3 = { hidden_size: 8, num_attention_heads: 2, rope_theta: 10000, rope_scaling: { rope_type: 'llama3',
  factor: 32, low_freq_factor: 1, high_freq_factor: 4, original_max_position_embeddings: 8192 } };
const recipe = { sourceRotaryFrequencies: policy, inference: { rope: { ropeTheta: 10000 } } };
await applySourceRotaryFrequencies(recipe, {}, tensors, read);
assert.deepEqual(recipe.inference.rope, { ropeTheta: 10000, ropeInverseFrequencies: values });
await assert.rejects(() => applySourceRotaryFrequencies(
  { ...recipe, inference: { rope: { ropeInverseFrequencies: [1] } } }, {}, tensors, read), /conflicts with source tensors/);
const llama = { sourceRotaryFrequencies: null, inference: { rope: { ropeTheta: 10000 } } };
await applySourceRotaryFrequencies(llama, llama3, [], read);
assert.deepEqual(llama.inference.rope, { ropeTheta: 10000, ropeInverseFrequencies: [1, Math.fround(0.01)] });
const plain = { sourceRotaryFrequencies: null, inference: { rope: { ropeTheta: 10000 } } }, before = plain.inference;
await applySourceRotaryFrequencies(plain, { hidden_size: 8, num_attention_heads: 2 }, [], read);
assert.equal(plain.inference, before);
console.log('source-rotary-frequencies.test: ok');
