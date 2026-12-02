import assert from 'node:assert/strict';
import { BindGroupCache } from '../../src/gpu/bind-group-cache.js';
import {
  getActiveBindGroupCache,
  setActiveBindGroupCache,
  wrapDeviceCreateBindGroup,
} from '../../src/gpu/device-bindings.js';

let created = 0;
const create = (descriptor) => ({ id: (created += 1), descriptor });
const buffer = (size = 64) => ({ size, usage: 0, destroy() {} });
const entry = (binding, resourceBuffer, extra = {}) => ({ binding, resource: { buffer: resourceBuffer, ...extra } });

// 1. Identical buffer-only descriptors share one bind group; any difference creates another.
{
  const cache = new BindGroupCache();
  const layout = {};
  const a = buffer();
  const b = buffer();
  const first = cache.resolve({ layout, entries: [entry(0, a), entry(1, b)] }, create);
  assert.equal(cache.resolve({ label: 'other label', layout, entries: [entry(0, a), entry(1, b)] }, create), first);
  assert.equal(cache.resolve({ layout, entries: [entry(0, a), entry(1, b, { offset: 0 })] }, create), first,
    'an omitted offset is offset 0');

  const different = [
    { layout: {}, entries: [entry(0, a), entry(1, b)] },
    { layout, entries: [entry(0, a), entry(1, buffer())] },
    { layout, entries: [entry(0, a), entry(2, b)] },
    { layout, entries: [entry(0, a), entry(1, b, { offset: 16 })] },
    { layout, entries: [entry(0, a), entry(1, b, { size: 32 })] },
    { layout, entries: [entry(0, a)] },
  ];
  for (const descriptor of different) {
    assert.notEqual(cache.resolve(descriptor, create), first);
  }
  assert.deepEqual(cache.getStats(), { entries: 7, hits: 2, misses: 7, bypassed: 0, resets: 0 });
}

// 2. A descriptor with a non-buffer resource is created every time and never stored.
{
  const cache = new BindGroupCache();
  const layout = {};
  const view = { textureView: true };
  const descriptor = { layout, entries: [entry(0, buffer()), { binding: 1, resource: view }] };
  assert.notEqual(cache.resolve(descriptor, create), cache.resolve(descriptor, create));
  assert.deepEqual(cache.getStats(), { entries: 0, hits: 0, misses: 0, bypassed: 2, resets: 0 });
}

// 3. At the entry limit the cache starts again empty instead of growing.
{
  const cache = new BindGroupCache({ maxEntries: 2 });
  const layout = {};
  const buffers = [buffer(), buffer(), buffer()];
  const groups = buffers.map((item) => cache.resolve({ layout, entries: [entry(0, item)] }, create));
  assert.equal(cache.getStats().resets, 1);
  assert.equal(cache.getStats().entries, 1);
  assert.equal(cache.resolve({ layout, entries: [entry(0, buffers[2])] }, create), groups[2]);
  assert.notEqual(cache.resolve({ layout, entries: [entry(0, buffers[0])] }, create), groups[0]);
  assert.throws(() => new BindGroupCache({ maxEntries: 0 }), /positive integer/);
}

// 4. The device wrapper uses a cache only while one is active for that device.
{
  let native = 0;
  const device = { createBindGroup: (descriptor) => ({ native: (native += 1), descriptor }) };
  wrapDeviceCreateBindGroup(device);
  const descriptor = { layout: {}, entries: [entry(0, buffer())] };

  assert.notEqual(device.createBindGroup(descriptor), device.createBindGroup(descriptor));
  assert.equal(native, 2);

  const cache = new BindGroupCache();
  setActiveBindGroupCache(device, cache);
  assert.equal(getActiveBindGroupCache(device), cache);
  const cached = device.createBindGroup(descriptor);
  assert.equal(device.createBindGroup(descriptor), cached);
  assert.equal(native, 3);

  setActiveBindGroupCache(device, null);
  assert.equal(getActiveBindGroupCache(device), null);
  assert.notEqual(device.createBindGroup(descriptor), cached);
  assert.equal(native, 4);
}

{
  const layout = {};
  const shared = buffer();
  const other = buffer();
  const caches = [new BindGroupCache(), new BindGroupCache()];
  for (const cache of caches) {
    cache.resolve({ layout, entries: [entry(0, shared)] }, create);
    cache.resolve({ layout, entries: [entry(0, other)] }, create);
  }
  shared.destroy();
  for (const cache of caches) assert.equal(cache.getStats().entries, 1);
  other.destroy();
  for (const cache of caches) assert.equal(cache.getStats().entries, 0);
}

console.log('bind-group-cache.test: passed');
