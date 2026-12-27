import assert from 'node:assert/strict';
import { resolveFlashPrefill } from '../../src/inference/pipelines/text/attention/flash-prefill.js';

// A model's file may ask for flash prefill although its graph names no kernel for it. The setting
// must then say what runs; only a caller who asks for it is refused.
const [plain, flash] = ['attention_head256_f16kv.wgsl', 'attention_prefill_flash_head256_f16kv.wgsl'];
const path = (kernel) => ({
  id: kernel, prefill: { steps: [{ op: 'attention', kernel, entry: 'main' }] }, decode: { steps: [] },
});
const config = (value) => ({ inference: { session: { useFlashPrefillAttention: value, other: 1 } } });
const resolve = (value, overrides, kernelPath) => resolveFlashPrefill(config(value), overrides, { numLayers: 2 }, kernelPath);
const setting = (...args) => resolve(...args).inference.session.useFlashPrefillAttention;
const asked = { inference: { session: { useFlashPrefillAttention: true } } };

// A plain load: the library's default is already in place.
assert.equal(setting(false, null, path(plain)), false);
// A configuration without the setting: the file's true counts only with the kernel.
for (const overrides of [{}, { inference: {} }, { inference: { session: { useFlashPrefillAttention: null } } }]) {
  assert.deepEqual(resolve(true, overrides, path(plain)), config(false));
  assert.equal(setting(true, overrides, path(flash)), true);
}
// The caller's own true, passed to the load or set globally.
for (const overrides of [asked, null]) {
  assert.throws(() => resolve(true, overrides, path(plain)), /flash prefill kernel for 0 of its 2 attention layers/);
  assert.equal(setting(true, overrides, path(flash)), true);
}
const mixed = {
  ...path(plain), id: 'mixed', layerOverrides: [{ layers: [1], steps: path(flash).prefill.steps }],
};
assert.throws(() => resolve(true, {}, mixed), /for 1 of its 2 attention layers/);
console.log('flash-prefill-setting.test: ok');
