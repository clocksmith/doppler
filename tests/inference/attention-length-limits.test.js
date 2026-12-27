import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { resolveAttentionPlanForTest } from '../../src/gpu/kernels/attention.js';
import { assertDecodeLengthLimits } from '../../src/inference/pipelines/text/loading/model-load.js';
import { KERNEL_CONFIGS } from '../../src/config/kernel-registry-contract.js';

// A shader that keeps one score per key in workgroup memory returns without a result when it is
// given more keys. So the registry must state the limit, and a load must refuse a longer cache.
const attention = Object.entries(KERNEL_CONFIGS).filter(([operation]) => operation.startsWith('attention'))
  .flatMap(([operation, variants]) => Object.values(variants).map((config) => ({ ...config, operation })));
for (const { operation, variant, shaderFile, variantMetadata } of attention) {
  const source = await fs.readFile(new URL(`../../src/gpu/kernels/${shaderFile}`, import.meta.url), 'utf8');
  const limit = source.match(/^const MAX_KV_LEN: u32 = (\d+)u;/m)?.[1];
  assert.equal(variantMetadata?.maxKVLen, limit && Number(limit), `${operation}/${variant}`);
}

const named = ({ variant, shaderFile, entryPoint }) => {
  const steps = [{ op: 'attention', kernel: shaderFile, entry: entryPoint }];
  return { id: variant, name: variant, activationDtype: 'f32', decode: { steps }, prefill: { steps: [] } };
};
const decode = attention.filter(({ operation, variant }) => operation === 'attention' && variant.startsWith('decode'));
const limited = decode.filter(({ variantMetadata }) => variantMetadata?.maxKVLen);
assert.deepEqual(limited.map(({ variant }) => variant), ['decode_paged_f16', 'decode_paged_f16kv', 'decode_subgroup']);

const model = { numLayers: 2, slidingWindow: null, layerTypes: null };
for (const config of limited) {
  const { variant, variantMetadata: { maxKVLen } } = config;
  assertDecodeLengthLimits(model, named(config), maxKVLen);
  assert.throws(() => assertDecodeLengthLimits(model, named(config), maxKVLen + 1),
    new RegExp(`"${variant}" requires maxSeqLen <= ${maxKVLen}; got ${maxKVLen + 1}`));
  // A window bounds what a layer sees, but only in the layers that have one.
  const windowed = { ...model, slidingWindow: 512, layerTypes: ['sliding_attention', 'sliding_attention'] };
  assertDecodeLengthLimits(windowed, named(config), 8192);
  assert.throws(() => assertDecodeLengthLimits({ ...windowed, slidingWindow: maxKVLen + 1 }, named(config), 8192));
  assert.throws(() => assertDecodeLengthLimits({ ...windowed, layerTypes: ['sliding_attention', 'full_attention'] }, named(config), 8192));
}
for (const config of decode.filter((entry) => !limited.includes(entry))) assertDecodeLengthLimits(model, named(config), 1e6);
assertDecodeLengthLimits(model, null, 1e6);

// The kernels that GPUs without subgroups decode with take any length.
for (const variant of ['decode_chunked_f16', 'decode_chunked_f16kv']) {
  for (const keys of [1, 2048, 2049, 100_000]) {
    const plan = resolveAttentionPlanForTest(1, keys, 256, 8, 'f16', variant.endsWith('kv') ? 'f32' : 'f16', 65536,
      { hasSubgroups: false, hasF16: true }, 0, false, named(KERNEL_CONFIGS.attention[variant]));
    assert.deepEqual([plan.variant, plan.workgroups], [variant, 8]);
  }
}
console.log(`attention-length-limits.test: ok (${limited.map(({ variant }) => variant).join(', ')})`);
