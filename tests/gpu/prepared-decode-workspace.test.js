import assert from 'node:assert/strict';
import { PreparedDecodeWorkspace, describeCachedBindGroup } from '../../src/gpu/prepared-decode-workspace.js';

globalThis.GPUBufferUsage = { STORAGE: 1, COPY_SRC: 2, COPY_DST: 4 };
let destroyed = 0, created = 0, bound = 0, fail = false;
const device = {
  createBuffer({ size }) {
    if (fail) throw new Error('allocation failure');
    created++;
    return { size, destroy() { destroyed++; } };
  },
  createBindGroup() { bound++; return {}; },
};
const owner = new PreparedDecodeWorkspace(device);
const a = owner.getBuffer('L0:q', 64), b = owner.getBuffer('L1:q', 64);
assert.equal(owner.getBuffer('L0:q', 64), a);
assert.equal(owner.getBufferSlot(a), 'L0:q');
assert.equal(owner.getBufferSlot({}), null, 'borrowed buffers have no prepared slot identity');
assert.notEqual(a, b, 'different layers cannot share live projection storage');
assert.throws(() => owner.getBuffer('L0:q', 128), /changed size/);
fail = true;
assert.throws(() => owner.getBuffer('new', 64), /allocation failure/);
fail = false;
assert.equal(owner.getStats().buffers, 2, 'failed allocation never becomes an owned slot');
const layout = {}, descriptor = { layout, entries: [{ binding: 0, resource: { buffer: a, offset: 0, size: 32 } }] };
const first = owner.getBindGroup('q', descriptor);
assert.equal(owner.getBindGroup('q', descriptor), first);
assert.equal(bound, 1);
descriptor.entries[0].resource.size = 64;
assert.notEqual(owner.getBindGroup('q', descriptor), first, 'range changes cannot reuse a binding');
descriptor.entries[0].resource.buffer = b;
owner.getBindGroup('q', descriptor);
owner.getBindGroup('q', { ...descriptor, layout: {} });
assert.equal(bound, 4, 'buffers and layouts participate in exact binding identity');
const kept = { layout, label: 'kept', entries: [{ binding: 0, resource: { buffer: a, offset: 0, size: 32 } }] };
const keptGroup = owner.getCachedBindGroup(kept), slotGroup = owner.getBindGroup('kept', kept);
assert.equal(owner.getCachedBindGroup(kept), keptGroup);
kept.entries[0].resource.size = 64;
assert.notEqual(owner.getCachedBindGroup(kept), keptGroup, 'a kept group is reused for its exact ranges only');
for (const bindGroup of [keptGroup, slotGroup]) assert.deepEqual(describeCachedBindGroup(bindGroup),
  { bindGroup, layout, label: 'kept', entries: [{ binding: 0, resource: { buffer: a, offset: 0, size: 32 } }] },
  'a kept group still describes what it binds after its caller reuses the descriptor');
assert.equal(describeCachedBindGroup({}), undefined);
assert.equal(owner.ownsBuffer(a), true);
assert.equal(owner.ownsBuffer({}), false);
// Equal buffer and range keys are only candidates. A changed binding must miss.
const rebound = { layout, entries: [{ ...descriptor.entries[0], binding: 1 }] };
assert.notEqual(owner.getCachedBindGroup(descriptor), owner.getCachedBindGroup(rebound));

// Keep every buffer live, as in a pool shared across requests. No GC timing
// assumptions: a lookup of the oldest descriptor must miss after eviction.
const pool = Array.from({ length: 2049 }, () => ({}));
const varying = (buffer, offset = 0) => ({
  layout, entries: [{ binding: 0, resource: { buffer, offset, size: 32 } }],
});
for (const read of [
  (cache, i) => cache.getCachedBindGroup(varying(pool[i])),
  (cache, i) => cache.getCachedBindGroup(varying(pool[0], i * 256)),
  (cache, i) => cache.getBindGroup(`slot-${i}`, varying(pool[i])),
]) {
  const cache = new PreparedDecodeWorkspace(device);
  const lookup = i => read(cache, i);
  const oldest = lookup(0);
  let latest;
  for (let i = 1; i < pool.length; i++) latest = lookup(i);
  assert.equal(lookup(pool.length - 1), latest, 'the current binding is reusable');
  assert.notEqual(lookup(0), oldest, 'the workspace must evict old bindings even for live buffers');
  assert.equal(cache.getStats().bindings, 2048);
  cache.release();
  assert.equal(cache.getStats().bindings, 0);
}
const iterableOwner = new PreparedDecodeWorkspace({
  createBindGroup({ entries }) {
    assert.deepEqual([...entries], descriptor.entries, 'cache lookup must not consume the device input');
    return {};
  },
});
const fromIterator = iterableOwner.getCachedBindGroup({ layout, entries: descriptor.entries.values() });
assert.equal(iterableOwner.getCachedBindGroup(descriptor), fromIterator);
iterableOwner.release();

const secondOwner = new PreparedDecodeWorkspace(device);
assert.notEqual(secondOwner.getBuffer('L0:q', 64), a, 'sessions cannot alias scratch');
owner.release(); owner.release();
assert.equal(destroyed, 2);
assert.equal(owner.getStats().bindings, 0);
assert.throws(() => owner.getBuffer('q', 64), /released/);
assert.throws(() => owner.getBindGroup('q', descriptor), /released/);
assert.throws(() => owner.getBufferSlot(a), /released/);
secondOwner.release();
assert.equal(created, destroyed);
let lose;
const lostDevice = { ...device, lost: new Promise(resolve => { lose = resolve; }) };
const lostOwner = new PreparedDecodeWorkspace(lostDevice);
const live = lostOwner.getBuffer('q', 64);
lose({ reason: 'unknown', message: 'injected loss' });
await Promise.resolve();
assert.throws(() => lostOwner.getBuffer('q', 64), /lost/);
assert.throws(() => lostOwner.getBindGroup('q', { layout, entries: [] }), /lost/);
assert.equal(lostOwner.ownsBuffer(live), true, 'loss does not discard the cleanup owner');
lostOwner.release();
assert.equal(created, destroyed);
console.log('prepared-decode-workspace: passed ownership, identity, failure and device-loss checks');
