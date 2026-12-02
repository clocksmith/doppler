import assert from 'node:assert/strict';
import { resolveRuntimeConfig } from '../../src/config/runtime.js';
import { mergeRuntimeValues } from '../../src/config/runtime-merge.js';
import { BindGroupCache } from '../../src/gpu/bind-group-cache.js';
import { getActiveBindGroupCache } from '../../src/gpu/device-bindings.js';
import { setDevice } from '../../src/gpu/device.js';
import { BufferUsage, getBufferPool } from '../../src/memory/buffer-pool.js';
import { setDeviceMemoryBudget } from '../../src/memory/device-budget.js';
import { withLoopDecodeBindGroupReuse } from '../../src/inference/pipelines/text/loop/loop-transaction.js';

// The fixed-loop decode reuse is opt-in. This pins the gate: it runs only for a fixed-loop state
// when DOPPLER_LOOP_BIND_GROUP_REUSE is 1 or true, and otherwise touches neither the session nor
// the buffer pool.

const SWITCH = 'DOPPLER_LOOP_BIND_GROUP_REUSE';
const savedSwitch = process.env[SWITCH];

const device = {
  features: new Set(),
  limits: { maxBufferSize: 2 ** 28, maxStorageBufferBindingSize: 2 ** 28 },
  lost: new Promise(() => {}),
  queue: { submit() {}, onSubmittedWorkDone: async () => {} },
  createBuffer: ({ size, usage }) => ({ size, usage, destroy() {} }),
  createBindGroup: (descriptor) => ({ descriptor }),
};
setDeviceMemoryBudget(device, 2 ** 30);
setDevice(device, { platformConfig: null });

function createSession() {
  const session = {
    destroyed: false,
    calls: [],
    cache: new BindGroupCache(),
    reserve: [],
    getDecodeBindGroupCache() { session.calls.push('cache'); return session.cache; },
    takeDecodeBufferReserve() {
      session.calls.push('take');
      const reserve = session.reserve;
      session.reserve = [];
      return reserve;
    },
    setDecodeBufferReserve(buffers) { session.calls.push('set'); session.reserve = buffers; },
  };
  return session;
}

const fixedLoopState = (session) => ({
  modelConfig: { executionSchedule: { kind: 'fixed-loop' } },
  loopSession: session,
  stats: {},
});

// One decode step as the gate sees it: a temporary buffer and the same bind group twice.
function createStep(observed) {
  return async () => {
    observed.activeCache = getActiveBindGroupCache(device);
    const pool = getBufferPool(device);
    const buffer = pool.acquire(64, BufferUsage.STORAGE, 'gate_step');
    const descriptor = { layout: observed.layout, entries: [{ binding: 0, resource: { buffer } }] };
    observed.sameBindGroup = device.createBindGroup(descriptor) === device.createBindGroup(descriptor);
    pool.release(buffer);
    return 'stepped';
  };
}

async function runStep(value, state) {
  if (value === undefined) delete process.env[SWITCH];
  else process.env[SWITCH] = value;
  const observed = { layout: {} };
  const result = await withLoopDecodeBindGroupReuse(state, createStep(observed));
  assert.equal(result, 'stepped', `the step runs and its result is returned (${String(value)})`);
  return observed;
}

try {
  // 1. Off: unset, 0, false, and values that are not an explicit opt-in.
  for (const value of [undefined, '0', 'false', '', 'on', 'TRUE', '2']) {
    const session = createSession();
    const state = fixedLoopState(session);
    const observed = await runStep(value, state);
    const label = `switch ${JSON.stringify(value)}`;
    assert.equal(observed.activeCache, null, `${label}: no bind-group cache is active`);
    assert.equal(observed.sameBindGroup, false, `${label}: bind groups are created each time`);
    assert.deepEqual(session.calls, [], `${label}: the session is not touched`);
    assert.deepEqual(session.reserve, [], `${label}: no buffer is held back`);
    assert.deepEqual(state.stats, {}, `${label}: no reuse counters are reported`);
  }

  // 2. On: 1 and true.
  for (const value of ['1', 'true']) {
    const session = createSession();
    const state = fixedLoopState(session);
    const observed = await runStep(value, state);
    const label = `switch ${JSON.stringify(value)}`;
    assert.equal(observed.activeCache, session.cache, `${label}: the session cache is active during the step`);
    assert.equal(observed.sameBindGroup, true, `${label}: a repeated bind group is reused`);
    assert.equal(getActiveBindGroupCache(device), null, `${label}: the cache is inactive after the step`);
    assert.deepEqual(session.calls, ['cache', 'take', 'set']);
    assert.equal(session.reserve.length, 1, `${label}: the step's buffer is held for the next step`);
    assert.deepEqual(state.stats, { loopBindGroupHits: 1, loopBindGroupMisses: 1 });
    getBufferPool(device).releaseOrderedReuse(session.reserve);
  }

  const runtimeHint = value => ({ inference: { session: { decodeLoop: { bindGroupReuse: value } } } });
  assert.equal(resolveRuntimeConfig().inference.session.decodeLoop?.bindGroupReuse, undefined);
  assert.throws(() => resolveRuntimeConfig(runtimeHint('true')), /bindGroupReuse must be a boolean/);
  const capsule = runtimeHint(false);
  const profile = runtimeHint(false);
  for (const setting of [true, false]) {
    const session = createSession();
    const state = fixedLoopState(session);
    state.runtimeConfig = resolveRuntimeConfig(
      mergeRuntimeValues(mergeRuntimeValues(capsule, profile), runtimeHint(setting))
    );
    const observed = await runStep(setting ? '0' : '1', state);
    assert.equal(observed.sameBindGroup, setting, 'explicit runtime config wins over Node');
    getBufferPool(device).releaseOrderedReuse(session.reserve);
  }

  // 3. On, but not a fixed-loop model: unchanged.
  {
    const session = createSession();
    const state = { ...fixedLoopState(session), modelConfig: { executionSchedule: { kind: 'layer-stack' } } };
    const observed = await runStep('1', state);
    assert.equal(observed.activeCache, null);
    assert.deepEqual(session.calls, []);
  }

  // 4. No process object, as in a browser page: off, even though the switch says on.
  {
    process.env[SWITCH] = '1';
    const session = createSession();
    const observed = { layout: {} };
    const step = createStep(observed);
    const nodeProcess = globalThis.process;
    let pending;
    try {
      globalThis.process = undefined;
      pending = withLoopDecodeBindGroupReuse(fixedLoopState(session), step);
    } finally {
      globalThis.process = nodeProcess;
    }
    assert.equal(await pending, 'stepped');
    assert.equal(observed.activeCache, null, 'without a process environment the reuse stays off');
    assert.deepEqual(session.calls, []);
  }
  for (const setting of [true, false]) {
    const session = createSession();
    const state = fixedLoopState(session);
    state.runtimeConfig = { inference: { session: { decodeLoop: { bindGroupReuse: setting } } } };
    const observed = { layout: {} };
    const nodeProcess = globalThis.process;
    let pending;
    try {
      globalThis.process = undefined;
      pending = withLoopDecodeBindGroupReuse(state, createStep(observed));
    } finally {
      globalThis.process = nodeProcess;
    }
    assert.equal(await pending, 'stepped');
    assert.equal(observed.sameBindGroup, setting, 'browser-style config works without process');
    getBufferPool(device).releaseOrderedReuse(session.reserve);
  }
} finally {
  if (savedSwitch === undefined) delete process.env[SWITCH];
  else process.env[SWITCH] = savedSwitch;
  setDevice(null, { platformConfig: null });
}

console.log('loop-decode-reuse-gate.test: passed');
