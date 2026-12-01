import assert from 'node:assert/strict';
import { cpSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

globalThis.GPUBufferUsage ??= { MAP_READ: 0x1, COPY_SRC: 0x4, COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80 };
globalThis.GPUMapMode ??= { READ: 0x1 };

const { setPlatformsBaseUrl } = await import('../../src/config/platforms/loader.js');
const { getKernelCapabilities, getPlatformConfig, initDevice, resetDeviceState } = await import('../../src/gpu/device.js');
const { buildGenerationBackendIdentity } = await import('../../src/client/model-host/model-evidence.js');

const PLATFORMS = fileURLToPath(new URL('../../src/config/platforms/', import.meta.url));
const limits = {
  maxStorageBufferBindingSize: 1 << 20, maxBufferSize: 1 << 20, maxComputeWorkgroupSizeX: 256,
  maxComputeWorkgroupSizeY: 1, maxComputeWorkgroupSizeZ: 1, maxComputeInvocationsPerWorkgroup: 256,
  maxComputeWorkgroupStorageSize: 16384, maxStorageBuffersPerShaderStage: 8, maxUniformBufferBindingSize: 65536,
};
const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} };
const fakeDevice = () => ({
  features: new Set(), limits, lost: new Promise(() => {}),
  queue: { submit() {}, writeBuffer() {}, onSubmittedWorkDone: () => Promise.resolve() },
  createBuffer: ({ size, usage }) => ({ size, usage, destroy() {}, unmap() {}, mapAsync: () => Promise.resolve() }),
  createBindGroup: (descriptor) => descriptor,
  createCommandEncoder: () => ({ beginComputePass: () => pass, copyBufferToBuffer() {}, finish: () => ({}) }),
  createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
  createShaderModule: () => ({}), destroy() {},
});
// A fake adapter: no real GPU is opened.
const adapter = {
  features: new Set(), limits,
  info: { vendor: 'apple', architecture: 'metal-3', device: 'apple-m3', description: 'Apple M3 Pro' },
  requestDevice: async () => fakeDevice(),
};

async function resolveWith(prepare) {
  const directory = mkdtempSync(path.join(tmpdir(), 'doppler-platforms-'));
  const navigatorDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true, value: { gpu: { requestAdapter: async () => adapter } },
  });
  try {
    cpSync(PLATFORMS, directory, { recursive: true, filter: (source) => !source.endsWith('.ts') });
    prepare(directory);
    setPlatformsBaseUrl(`${pathToFileURL(directory).href}/`);
    resetDeviceState();
    await initDevice();
    const capabilities = getKernelCapabilities();
    return {
      resolved: getPlatformConfig(), capabilities,
      evidence: buildGenerationBackendIdentity({ kernelCapabilities: capabilities }),
    };
  } finally {
    resetDeviceState();
    setPlatformsBaseUrl(null);
    Object.defineProperty(globalThis, 'navigator', navigatorDescriptor);
    rmSync(directory, { recursive: true, force: true });
  }
}
const ids = (failures) => failures.map(({ platformId }) => platformId);

{
  const { resolved, capabilities, evidence } = await resolveWith(() => {});
  assert.equal(resolved.platform.id, 'apple-m3');
  assert.deepEqual(Object.keys(resolved), ['platform', 'capabilities'], 'a successful load keeps its shape');
  assert.ok(!('platformLoadFailures' in capabilities) && !('platformLoadFailures' in evidence));
}
{
  const { resolved, capabilities, evidence } = await resolveWith((directory) => rmSync(path.join(directory, 'apple-m3.json')));
  assert.notEqual(resolved.platform.id, 'apple-m3', 'routing after a lost profile is unchanged');
  assert.deepEqual(ids(capabilities.platformLoadFailures), ['apple-m3']);
  assert.match(capabilities.platformLoadFailures[0].message, /\S/);
  assert.deepEqual(evidence.platformLoadFailures, ['apple-m3']);
}
{
  const { capabilities, evidence } = await resolveWith((directory) => writeFileSync(path.join(directory, 'amd-rdna3.json'), '{'));
  // The Apple profile matches before the broken file is read, so nothing was lost.
  assert.ok(!('platformLoadFailures' in capabilities) && !('platformLoadFailures' in evidence));
}
{
  const { resolved, capabilities, evidence } = await resolveWith((directory) => rmSync(directory, { recursive: true }));
  assert.equal(resolved.platform.id, 'unknown');
  const expected = ['apple-m3', 'apple-m2', 'apple-m1', 'amd-strix-halo-gfx1151', 'nvidia-rtx40', 'nvidia-rtx30', 'amd-rdna3', 'generic'];
  assert.deepEqual(ids(capabilities.platformLoadFailures), expected);
  assert.deepEqual(evidence.platformLoadFailures, expected);
}
{
  // Detection itself throws, so no platform reaches kernel selection at all.
  const info = adapter.info;
  adapter.info = null;
  try {
    const { resolved, capabilities, evidence } = await resolveWith(() => {});
    assert.equal(resolved, null);
    assert.deepEqual(ids(capabilities.platformLoadFailures), ['platform-initialization']);
    assert.deepEqual(evidence.platformLoadFailures, ['platform-initialization']);
  } finally {
    adapter.info = info;
  }
}

console.log('platform-load-failure.test: ok');
