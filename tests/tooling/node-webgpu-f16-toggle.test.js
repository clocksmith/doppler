// Dawn withholds shader-f16 on NVIDIA Vulkan drivers older than 615.71 (Jetson
// Orin: 540.4) unless vulkan_enable_f16_on_nvidia is set. Both Node bootstrap
// defaults (the module and the provider-v1 contract) must carry it.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { DEFAULT_CREATE_ARGS } from '../../src/tooling/node-webgpu.js';

const toggles = (args) => args.flatMap((a) => a.startsWith('enable-dawn-features=') ? a.slice(21).split(',') : []);

test('node WebGPU default create args enable f16 on NVIDIA Vulkan', () => {
  assert.ok(toggles(DEFAULT_CREATE_ARGS).includes('vulkan_enable_f16_on_nvidia'));
  assert.ok(toggles(DEFAULT_CREATE_ARGS).includes('allow_unsafe_apis'));
});

test('provider-v1 contract matches the module defaults', () => {
  const contract = JSON.parse(fs.readFileSync(new URL('../../src/tooling/node-webgpu-provider.v1.json', import.meta.url), 'utf8'));
  const webgpu = contract.providers.find((p) => p.id === 'webgpu');
  assert.deepEqual(webgpu.gpu.args[0], [...DEFAULT_CREATE_ARGS]);
});
