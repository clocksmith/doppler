import test from 'node:test';
import assert from 'node:assert/strict';
import { setImmediate as realNodeSetImmediate, setTimeout as realNodeSetTimeout } from 'node:timers';
import { installNodeWebGpuPollThrottle } from '../../src/tooling/node-webgpu-poll-throttle.js';
import {
  ensureNodeWebGPUAvailable,
  getNodeWebGpuPollThrottleState,
  releaseNodeWebGPU,
} from '../../src/tooling/node-webgpu.js';
import { createDopplerRuntimeService } from '../../src/client/model-host/index.js';
import { doppler as nodeDoppler } from '../../src/client/doppler-api.js';
import { doppler as browserDoppler } from '../../src/client/doppler-api.browser.js';
import { resetRuntimeConfig, resolveRuntimeConfig, setRuntimeConfig } from '../../src/config/runtime.js';
import {
  TEST_CAPSULE_AUTHORITY,
  TEST_CAPSULE_PUBLIC_KEY,
  createSignedCapsuleFixture,
} from '../helpers/capsule-v2-fixture.js';

// Constructs an unnamed function whose Function.prototype.toString() includes
// "[native code]", matching Dawn's C++ Napi::Function::New(env, lambda).
function makeMockDawnNativeCb(fn) {
  const bound = fn.bind(null);
  Object.defineProperty(bound, 'name', { value: '', configurable: true });
  return bound;
}

function createFakeDawnClasses(targetGlobal) {
  class FakeBuffer {
    constructor(ticksToComplete = 3, { onTick = null, throwInTick = false, throwSync = false, usage = 1 } = {}) {
      this._ticksToComplete = ticksToComplete;
      this._onTick = onTick;
      this._throwInTick = throwInTick;
      this._throwSync = throwSync;
      this.usage = usage;
    }

    mapAsync() {
      if (this._throwSync) {
        throw new Error('sync-map-failure');
      }
      return new Promise((resolve, reject) => {
        let remaining = this._ticksToComplete;
        const schedule = () => {
          targetGlobal.setImmediate(makeMockDawnNativeCb(() => {
            try {
              if (this._onTick) this._onTick(remaining);
              if (this._throwInTick) {
                throw new Error('tick-crash');
              }
              remaining -= 1;
              if (remaining <= 0) {
                resolve('mapped');
              } else {
                schedule();
              }
            } catch (err) {
              reject(err);
            }
          }));
        };
        schedule();
      });
    }
  }

  class FakeQueue {
    onSubmittedWorkDone() {
      return new Promise((resolve) => {
        let remaining = 2;
        const schedule = () => {
          targetGlobal.setImmediate(makeMockDawnNativeCb(() => {
            remaining -= 1;
            if (remaining <= 0) resolve();
            else schedule();
          }));
        };
        schedule();
      });
    }
  }

  class FakeDevice {
    constructor() {
      this.queue = new FakeQueue();
    }
    createBuffer(descOrTicks = 3, opts = {}) {
      if (descOrTicks && typeof descOrTicks === 'object') {
        return new FakeBuffer(descOrTicks.ticks ?? 3, { ...descOrTicks, ...opts, usage: descOrTicks.usage ?? opts.usage ?? 1 });
      }
      return new FakeBuffer(descOrTicks, opts);
    }
    createShaderModule() {
      return {
        getCompilationInfo() {
          return Promise.resolve({ messages: [] });
        },
      };
    }
    createComputePipelineAsync() {
      return Promise.resolve({ label: 'pipeline' });
    }
    popErrorScope() {
      return Promise.resolve(null);
    }
  }

  class FakeAdapter {
    async requestDevice() {
      return new FakeDevice();
    }
  }

  class FakeGPU {
    async requestAdapter() {
      return new FakeAdapter();
    }
  }

  return { FakeGPU, FakeAdapter, FakeDevice, FakeQueue, FakeBuffer };
}

test('scoped own-property spin hides setImmediate mutation, uses one mechanism for all intervals, skips non-MAP buffers, and keeps handles refd', async () => {
  let spinTicks = 0;
  let unrefCalled = false;
  let fakeNow = 0;
  const hostImmediateCalls = [];

  const fakeGlobal = {
    setImmediate(cb, ...args) {
      hostImmediateCalls.push({ cb, args });
      return realNodeSetImmediate(() => cb(...args));
    },
  };
  const origSetImmediate = fakeGlobal.setImmediate;

  const customScheduleImmediate = (cb) => {
    spinTicks += 1;
    fakeNow += 0.05;
    const handle = realNodeSetImmediate(cb);
    const origUnref = handle.unref.bind(handle);
    handle.unref = () => { unrefCalled = true; return origUnref(); };
    return handle;
  };

  const { FakeGPU, FakeBuffer } = createFakeDawnClasses(fakeGlobal);
  const origMapAsync = FakeBuffer.prototype.mapAsync;
  const gpu = new FakeGPU();
  const adapter = await gpu.requestAdapter();

  const handle = installNodeWebGpuPollThrottle({
    gpu,
    adapter,
    intervalMs: 0.2,
    targetGlobal: fakeGlobal,
    scheduleImmediate: customScheduleImmediate,
    nowMs: () => fakeNow,
  });

  try {
    assert.equal(handle.active, true);
    assert.equal(handle.reason, 'active');
    assert.strictEqual(fakeGlobal.setImmediate, origSetImmediate);

    const device = await adapter.requestDevice();

    // Non-MAP storage buffer (usage=0x80) gets NO own mapAsync wrapper.
    const storageBuf = device.createBuffer({ usage: 0x80 });
    assert.equal(Object.prototype.hasOwnProperty.call(storageBuf, 'mapAsync'), false);

    // MAP_READ buffer gets an own mapAsync wrapper; prototype stays untouched.
    const buf = device.createBuffer({ usage: 1, ticks: 3 });
    assert.equal(Object.prototype.hasOwnProperty.call(buf, 'mapAsync'), true);
    assert.strictEqual(FakeBuffer.prototype.mapAsync, origMapAsync);

    const p = buf.mapAsync();
    assert.strictEqual(fakeGlobal.setImmediate, origSetImmediate);

    assert.equal(await p, 'mapped');
    assert.strictEqual(fakeGlobal.setImmediate, origSetImmediate);
    assert.equal(hostImmediateCalls.length, 0);
    assert.equal(unrefCalled, false);
    assert.ok(spinTicks >= 12, `expected >=12 fine spin ticks for 3x0.2ms intervals, got ${spinTicks}`);

    // Queue onSubmittedWorkDone uses the same fine spin mechanism.
    const ticksBeforeQueue = spinTicks;
    await device.queue.onSubmittedWorkDone();
    assert.ok(spinTicks - ticksBeforeQueue >= 8);
  } finally {
    handle.uninstall();
  }

  assert.strictEqual(FakeBuffer.prototype.mapAsync, origMapAsync);
  assert.equal(Object.prototype.hasOwnProperty.call(gpu, 'requestAdapter'), false);
  assert.equal(Object.prototype.hasOwnProperty.call(adapter, 'requestDevice'), false);
  assert.strictEqual(fakeGlobal.setImmediate, origSetImmediate);
});

test('1.0 ms uses the exact same pure-JS spin mechanism (no silent jump to setTimeout)', async () => {
  let spinTicks = 0;
  let fakeNow = 0;
  const savedGlobalTimeout = globalThis.setTimeout;
  const fakeGlobal = {
    setImmediate() {
      throw new Error('Dawn native poll should be intercepted');
    },
  };
  const { FakeGPU } = createFakeDawnClasses(fakeGlobal);
  const gpu = new FakeGPU();
  const adapter = await gpu.requestAdapter();
  const handle = installNodeWebGpuPollThrottle({
    gpu,
    adapter,
    intervalMs: 1.0,
    targetGlobal: fakeGlobal,
    nowMs: () => fakeNow,
    scheduleImmediate: (cb) => {
      spinTicks += 1;
      fakeNow += 0.25;
      return realNodeSetImmediate(cb);
    },
  });

  globalThis.setTimeout = () => {
    throw new Error('setTimeout must never be called even for intervalMs >= 1');
  };

  try {
    const device = await adapter.requestDevice();
    const buf = device.createBuffer({ usage: 1, ticks: 2 });
    assert.equal(await buf.mapAsync(), 'mapped');
    assert.ok(spinTicks >= 8, `expected >=8 spin ticks for 2x1.0ms intervals, got ${spinTicks}`);
  } finally {
    globalThis.setTimeout = savedGlobalTimeout;
    handle.uninstall();
  }
});

test('uses node:timers setImmediate directly so host fake globalThis.setTimeout and globalThis.setImmediate cannot stall Doppler', async () => {
  const savedGlobalSetTimeout = globalThis.setTimeout;
  const fakeGlobal = {
    setImmediate() {
      throw new Error('host fake globalThis.setImmediate must not stall Dawn ticks');
    },
  };

  const { FakeGPU } = createFakeDawnClasses(fakeGlobal);
  const gpu = new FakeGPU();
  const adapter = await gpu.requestAdapter();

  // Exercise real node:timers setImmediate import directly (no custom scheduleImmediate).
  const handle = installNodeWebGpuPollThrottle({
    gpu,
    adapter,
    intervalMs: 0.2,
    targetGlobal: fakeGlobal,
  });

  globalThis.setTimeout = () => {
    throw new Error('host fake setTimeout must not be called by Doppler poll throttle');
  };

  try {
    const device = await adapter.requestDevice();
    const buf = device.createBuffer({ usage: 1, ticks: 2 });
    assert.equal(await buf.mapAsync(), 'mapped');
  } finally {
    globalThis.setTimeout = savedGlobalSetTimeout;
    handle.uninstall();
  }
});

test('closing/uninstalling session while a wait is in flight lets the promise finish and leaves global setImmediate original', async () => {
  const hostImmediateCalls = [];
  const fakeGlobal = {
    setImmediate(cb, ...args) {
      hostImmediateCalls.push(1);
      return realNodeSetImmediate(() => cb(...args));
    },
  };
  const origSetImmediate = fakeGlobal.setImmediate;
  const { FakeGPU } = createFakeDawnClasses(fakeGlobal);
  const gpu = new FakeGPU();
  const adapter = await gpu.requestAdapter();

  const handle = installNodeWebGpuPollThrottle({
    gpu,
    adapter,
    intervalMs: 0.5,
    targetGlobal: fakeGlobal,
  });

  const device = await adapter.requestDevice();
  let sawTick = 0;
  const buf = device.createBuffer({
    usage: 1,
    ticks: 4,
    onTick(remaining) {
      sawTick += 1;
      // Uninstall mid-wait while Dawn still has ticks remaining.
      if (remaining === 3) {
        handle.uninstall();
      }
    },
  });

  const pending = buf.mapAsync();
  const result = await pending;
  assert.equal(result, 'mapped');
  assert.equal(sawTick, 4);
  // After uninstall at remaining===3, remaining Dawn ticks fell back cleanly to orig setImmediate.
  assert.ok(hostImmediateCalls.length >= 2, `expected post-uninstall ticks to use orig setImmediate, got ${hostImmediateCalls.length}`);
  assert.strictEqual(fakeGlobal.setImmediate, origSetImmediate);
  assert.equal(Object.prototype.hasOwnProperty.call(gpu, 'requestAdapter'), false);

  // Also verify uninstalling immediately while the very first spin timer is in flight.
  const handle2 = installNodeWebGpuPollThrottle({
    gpu,
    adapter,
    intervalMs: 5,
    targetGlobal: fakeGlobal,
  });
  const device2 = await adapter.requestDevice();
  let sawTick2 = 0;
  const buf2 = device2.createBuffer({
    usage: 1,
    ticks: 3,
    onTick() {
      sawTick2 += 1;
    },
  });
  const pending2 = buf2.mapAsync();
  handle2.uninstall();
  assert.equal(await pending2, 'mapped');
  assert.equal(sawTick2, 3);
  assert.strictEqual(fakeGlobal.setImmediate, origSetImmediate);
});

test('synchronous JS listener inside Dawn ProcessEvents still hits original setImmediate', async () => {
  const jsImmediateHits = [];
  const fakeGlobal = {
    setImmediate(cb, ...args) {
      jsImmediateHits.push(cb.name || '(named-js)');
      return realNodeSetImmediate(() => cb(...args));
    },
  };
  const origSetImmediate = fakeGlobal.setImmediate;

  const { FakeGPU } = createFakeDawnClasses(fakeGlobal);
  const gpu = new FakeGPU();
  const adapter = await gpu.requestAdapter();

  const handle = installNodeWebGpuPollThrottle({
    gpu,
    adapter,
    intervalMs: 0.2,
    targetGlobal: fakeGlobal,
  });

  try {
    const device = await adapter.requestDevice();
    let listenerRan = false;
    const buf = device.createBuffer({
      usage: 1,
      ticks: 2,
      onTick(remaining) {
        if (remaining === 2) {
          fakeGlobal.setImmediate(function userErrorListener() {
            listenerRan = true;
          });
        }
      },
    });
    await buf.mapAsync();
    await new Promise((r) => realNodeSetTimeout(r, 10));
    assert.equal(listenerRan, true);
    assert.deepEqual(jsImmediateHits, ['userErrorListener']);
    assert.strictEqual(fakeGlobal.setImmediate, origSetImmediate);
  } finally {
    handle.uninstall();
  }
});

test('second user sharing WebGPU classes in same process is untouched by construction', async () => {
  let spinTicks = 0;
  let fakeNow = 0;
  const hostImmediateCalls = [];
  const fakeGlobal = {
    setImmediate(cb, ...args) {
      hostImmediateCalls.push(1);
      return realNodeSetImmediate(() => cb(...args));
    },
  };

  const { FakeGPU } = createFakeDawnClasses(fakeGlobal);
  const dopplerGpu = new FakeGPU();
  const dopplerAdapter = await dopplerGpu.requestAdapter();
  const otherUserGpu = new FakeGPU();
  const otherUserAdapter = await otherUserGpu.requestAdapter();

  const handle = installNodeWebGpuPollThrottle({
    gpu: dopplerGpu,
    adapter: dopplerAdapter,
    intervalMs: 0.2,
    targetGlobal: fakeGlobal,
    nowMs: () => fakeNow,
    scheduleImmediate: (cb) => {
      spinTicks += 1;
      fakeNow += 0.2;
      return realNodeSetImmediate(cb);
    },
  });

  try {
    const dopplerDevice = await dopplerAdapter.requestDevice();
    const dopplerBuf = dopplerDevice.createBuffer({ usage: 1, ticks: 2 });
    await dopplerBuf.mapAsync();
    assert.ok(spinTicks >= 2);
    assert.equal(hostImmediateCalls.length, 0);

    const otherDevice = await otherUserAdapter.requestDevice();
    const otherBuf = otherDevice.createBuffer({ usage: 1, ticks: 2 });
    assert.equal(Object.prototype.hasOwnProperty.call(otherBuf, 'mapAsync'), false);
    const ticksBefore = spinTicks;
    await otherBuf.mapAsync();
    assert.equal(spinTicks, ticksBefore);
    assert.equal(hostImmediateCalls.length, 2);
  } finally {
    handle.uninstall();
  }
});

test('restores globalThis.setImmediate on sync throw and tick throw', async () => {
  const fakeGlobal = {
    setImmediate(cb, ...args) {
      return realNodeSetImmediate(() => cb(...args));
    },
  };
  const orig = fakeGlobal.setImmediate;
  const { FakeGPU } = createFakeDawnClasses(fakeGlobal);
  const gpu = new FakeGPU();
  const adapter = await gpu.requestAdapter();
  const handle = installNodeWebGpuPollThrottle({
    gpu,
    adapter,
    intervalMs: 0.2,
    targetGlobal: fakeGlobal,
  });

  try {
    const device = await adapter.requestDevice();
    const syncThrowBuf = device.createBuffer({ usage: 1, ticks: 1 }, { throwSync: true });
    assert.throws(() => syncThrowBuf.mapAsync(), /sync-map-failure/);
    assert.strictEqual(fakeGlobal.setImmediate, orig);

    const tickThrowBuf = device.createBuffer({ usage: 1, ticks: 1 }, { throwInTick: true });
    await assert.rejects(() => tickThrowBuf.mapAsync(), /tick-crash/);
    assert.strictEqual(fakeGlobal.setImmediate, orig);
  } finally {
    handle.uninstall();
  }
});

test('frozen/non-writable globalThis.setImmediate fails open without throwing', () => {
  const frozenGlobal = Object.freeze({
    setImmediate(cb) { return realNodeSetImmediate(cb); },
  });
  const handle = installNodeWebGpuPollThrottle({
    gpu: {},
    intervalMs: 0.2,
    targetGlobal: frozenGlobal,
  });
  assert.equal(handle.active, false);
  assert.equal(handle.reason, 'global-not-writable');
});

test('future Dawn that never reads globalThis.setImmediate is a clean no-op', async () => {
  let spinTicks = 0;
  const fakeGlobal = {
    setImmediate() {
      throw new Error('future Dawn should not call setImmediate');
    },
  };
  class FutureBuffer {
    mapAsync() { return Promise.resolve('future-mapped'); }
  }
  class FutureDevice {
    createBuffer() { return new FutureBuffer(); }
  }
  class FutureAdapter {
    async requestDevice() { return new FutureDevice(); }
  }
  class FutureGPU {
    async requestAdapter() { return new FutureAdapter(); }
  }

  const gpu = new FutureGPU();
  const adapter = await gpu.requestAdapter();
  const handle = installNodeWebGpuPollThrottle({
    gpu,
    adapter,
    intervalMs: 0.2,
    targetGlobal: fakeGlobal,
    scheduleImmediate: (cb) => { spinTicks += 1; return realNodeSetImmediate(cb); },
  });
  try {
    const device = await adapter.requestDevice();
    const buf = device.createBuffer();
    assert.equal(await buf.mapAsync(), 'future-mapped');
    assert.equal(spinTicks, 0);
  } finally {
    handle.uninstall();
  }
});

test('disabled intervalMs (0 or null) installs zero wrappers and config validates (0, 5] bounds', () => {
  const disabled0 = installNodeWebGpuPollThrottle({ gpu: {}, intervalMs: 0 });
  assert.equal(disabled0.active, false);
  assert.equal(disabled0.reason, 'disabled');

  const disabledNull = installNodeWebGpuPollThrottle({ gpu: {}, intervalMs: null });
  assert.equal(disabledNull.active, false);
  assert.equal(disabledNull.reason, 'disabled');

  const defaultRuntime = resolveRuntimeConfig();
  assert.equal(defaultRuntime.shared.tooling.nodeWebGpuPollIntervalMs, null);

  assert.equal(
    resolveRuntimeConfig({ shared: { tooling: { nodeWebGpuPollIntervalMs: 0 } } }).shared.tooling.nodeWebGpuPollIntervalMs,
    0
  );
  assert.equal(
    resolveRuntimeConfig({ shared: { tooling: { nodeWebGpuPollIntervalMs: 0.2 } } }).shared.tooling.nodeWebGpuPollIntervalMs,
    0.2
  );
  assert.equal(
    resolveRuntimeConfig({ shared: { tooling: { nodeWebGpuPollIntervalMs: 5 } } }).shared.tooling.nodeWebGpuPollIntervalMs,
    5
  );
  assert.throws(
    () => resolveRuntimeConfig({ shared: { tooling: { nodeWebGpuPollIntervalMs: -1 } } }),
    /nodeWebGpuPollIntervalMs/
  );
  assert.throws(
    () => resolveRuntimeConfig({ shared: { tooling: { nodeWebGpuPollIntervalMs: Number.NaN } } }),
    /nodeWebGpuPollIntervalMs/
  );
  assert.throws(
    () => resolveRuntimeConfig({ shared: { tooling: { nodeWebGpuPollIntervalMs: 5.1 } } }),
    /nodeWebGpuPollIntervalMs/
  );
});

const WEBGPU_GLOBAL_NAMES = ['GPUBufferUsage', 'GPUShaderStage', 'GPUMapMode', 'GPUTextureUsage'];
const FAKE_DAWN_PROVIDER_SOURCE = `
  export const globals = Object.fromEntries(${JSON.stringify(WEBGPU_GLOBAL_NAMES)}.map((name) => [name, { marker: name }]));
  export function create() {
    const adapter = {
      async requestDevice() {
        return {
          queue: { onSubmittedWorkDone: async () => {} },
          createBuffer() { return { usage: 1, async mapAsync() {} }; },
          createShaderModule() { return { async getCompilationInfo() { return { messages: [] }; } }; },
          createComputePipelineAsync: async () => ({}),
          createRenderPipelineAsync: async () => ({}),
          popErrorScope: async () => null,
        };
      },
    };
    return {
      async requestAdapter() { return adapter; },
    };
  }
`;
const FAKE_DAWN_PROVIDER_URL = `data:text/javascript,${encodeURIComponent(FAKE_DAWN_PROVIDER_SOURCE)}`;

function makeFakeWebGpuProviderOptions(id = 'webgpu') {
  return {
    providers: [{
      id,
      kind: 'module',
      module: FAKE_DAWN_PROVIDER_URL,
      gpu: { kind: 'factory', path: 'create', args: [[]] },
      globals: Object.fromEntries(WEBGPU_GLOBAL_NAMES.map((name) => [name, `globals.${name}`])),
    }],
    adapterOptions: null,
    globals: { mode: 'replace' },
  };
}

const STOP_AFTER_WEBGPU_SOURCE = {
  modelId: 'synthetic-poll-wiring-test',
  url: 'file:///definitely-nonexistent-doppler-poll-test-dir/',
};
const STOP_AFTER_WEBGPU_POLICY = undefined;
const POST_WEBGPU_STOP_RE = /ENOENT|Failed to fetch manifest|fetch failed|not implemented|Unsupported/i;

function snapshotGlobals() {
  const keys = [...WEBGPU_GLOBAL_NAMES, 'navigator'];
  return new Map(keys.map((key) => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
}

function restoreGlobals(snapshot) {
  for (const [key, desc] of snapshot) {
    if (desc) Object.defineProperty(globalThis, key, desc);
    else Reflect.deleteProperty(globalThis, key);
  }
}

test('load and openCapsule pass runtimeConfig.shared.tooling.nodeWebGpuPollIntervalMs when Doppler opens fake webgpu provider', async () => {
  const saved = snapshotGlobals();
  const savedEnv = process.env.DOPPLER_NODE_WEBGPU_MODULE;
  delete process.env.DOPPLER_NODE_WEBGPU_MODULE;
  resetRuntimeConfig();
  await releaseNodeWebGPU();
  Reflect.deleteProperty(globalThis, 'navigator');

  try {
    const service = createDopplerRuntimeService({
      async ensureWebGPUAvailable(opts = {}) {
        const status = await ensureNodeWebGPUAvailable({
          runtimeConfig: opts?.runtimeConfig ?? null,
          providerOptions: makeFakeWebGpuProviderOptions('webgpu'),
        });
        if (!status.ok) throw new Error('WebGPU unavailable');
      },
      async resolveCapsuleInput() {
        return {
          capsule: {
            schema: 'doppler.capsule/v2',
            capsuleId: 'synthetic-capsule',
          },
          artifactStore: {
            async releaseBacking() {},
          },
        };
      },
    });

    // Case 1a: doppler.load(model, { runtimeConfig }) activates the throttle on first load.
    await assert.rejects(
      () => service.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
        runtimeConfig: { shared: { tooling: { nodeWebGpuPollIntervalMs: 0.2 } } },
      }),
      POST_WEBGPU_STOP_RE
    );
    assert.deepEqual(getNodeWebGpuPollThrottleState(), {
      active: true,
      intervalMs: 0.2,
      reason: 'active',
    });
    assert.equal(Object.prototype.hasOwnProperty.call(globalThis.navigator.gpu, 'requestAdapter'), true);
    await releaseNodeWebGPU();
    assert.equal(getNodeWebGpuPollThrottleState(), null);

    // Case 1b: openCapsule forwards runtimeConfig through device.getProfile() -> ensureWebGPUAvailable().
    const capsuleFixture = await createSignedCapsuleFixture();
    const capsuleAbort = new AbortController();
    const capsuleService = createDopplerRuntimeService({
      async ensureWebGPUAvailable(opts = {}) {
        const status = await ensureNodeWebGPUAvailable({
          runtimeConfig: opts?.runtimeConfig ?? null,
          providerOptions: makeFakeWebGpuProviderOptions('webgpu'),
        });
        if (!status.ok) throw new Error('WebGPU unavailable');
        capsuleAbort.abort(new Error('stop-after-capsule-webgpu'));
      },
      async resolveCapsuleInput(source, opts) {
        return { capsule: source, artifactStore: opts.artifactStore };
      },
    });
    await assert.rejects(
      () => capsuleService.openCapsule(capsuleFixture.capsule, {
        artifactStore: capsuleFixture.artifactStore,
        trustedSigners: { [TEST_CAPSULE_AUTHORITY]: TEST_CAPSULE_PUBLIC_KEY },
        signal: capsuleAbort.signal,
        runtimeConfig: { shared: { tooling: { nodeWebGpuPollIntervalMs: 0.05 } } },
      }),
      /stop-after-capsule-webgpu/
    );
    assert.deepEqual(getNodeWebGpuPollThrottleState(), {
      active: true,
      intervalMs: 0.05,
      reason: 'active',
    });
    assert.equal(Object.prototype.hasOwnProperty.call(globalThis.navigator.gpu, 'requestAdapter'), true);

    // Case 1c: null means "no preference", so global setRuntimeConfig applies when load passes null.
    await releaseNodeWebGPU();
    setRuntimeConfig({ shared: { tooling: { nodeWebGpuPollIntervalMs: 0.2 } } });
    await assert.rejects(
      () => service.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
        runtimeConfig: { shared: { tooling: { nodeWebGpuPollIntervalMs: null } } },
      }),
      POST_WEBGPU_STOP_RE
    );
    assert.deepEqual(getNodeWebGpuPollThrottleState(), {
      active: true,
      intervalMs: 0.2,
      reason: 'active',
    });
  } finally {
    resetRuntimeConfig();
    await releaseNodeWebGPU();
    restoreGlobals(saved);
    if (savedEnv === undefined) delete process.env.DOPPLER_NODE_WEBGPU_MODULE;
    else process.env.DOPPLER_NODE_WEBGPU_MODULE = savedEnv;
  }
});

test('public nodeDoppler.load rejects mismatched value after Doppler already opened WebGPU, and allows unset or same value', async () => {
  const saved = snapshotGlobals();
  const savedEnv = process.env.DOPPLER_NODE_WEBGPU_MODULE;
  delete process.env.DOPPLER_NODE_WEBGPU_MODULE;
  resetRuntimeConfig();
  await releaseNodeWebGPU();
  Reflect.deleteProperty(globalThis, 'navigator');

  try {
    // Open Doppler-owned fake webgpu session at 0.2 ms.
    const opened = await ensureNodeWebGPUAvailable({
      providerOptions: makeFakeWebGpuProviderOptions('webgpu'),
      runtimeConfig: { shared: { tooling: { nodeWebGpuPollIntervalMs: 0.2 } } },
    });
    assert.equal(opened.ok, true);
    assert.deepEqual(getNodeWebGpuPollThrottleState(), { active: true, intervalMs: 0.2, reason: 'active' });

    // Case 2a: Different positive value -> clear config error naming both values and process scope.
    await assert.rejects(
      () => nodeDoppler.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
        runtimeConfig: { shared: { tooling: { nodeWebGpuPollIntervalMs: 0.05 } } },
      }),
      (err) => {
        assert.equal(err.code, 'DOPPLER_CONFIG_INVALID');
        assert.match(err.message, /0\.05 ms/);
        assert.match(err.message, /0\.2 ms/);
        assert.match(err.message, /per process.*first load/i);
        return true;
      }
    );

    // Case 2b: Explicit 0 ("explicitly off") when opened at 0.2 ms -> clear config error naming both values.
    await assert.rejects(
      () => nodeDoppler.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
        runtimeConfig: { shared: { tooling: { nodeWebGpuPollIntervalMs: 0 } } },
      }),
      (err) => {
        assert.equal(err.code, 'DOPPLER_CONFIG_INVALID');
        assert.match(err.message, /off \(0\)/);
        assert.match(err.message, /0\.2 ms/);
        return true;
      }
    );

    // Case 2b-null: null ("no preference", e.g., passing a complete resolved config) when opened at 0.2 ms -> no error.
    await assert.rejects(
      () => nodeDoppler.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
        runtimeConfig: resolveRuntimeConfig(),
      }),
      POST_WEBGPU_STOP_RE
    );

    // Case 2c: Same value -> no error at WebGPU check.
    await assert.rejects(
      () => nodeDoppler.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
        runtimeConfig: { shared: { tooling: { nodeWebGpuPollIntervalMs: 0.2 } } },
      }),
      POST_WEBGPU_STOP_RE
    );

    // Case 2d: Not set -> no error at WebGPU check.
    await assert.rejects(
      () => nodeDoppler.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
      }),
      POST_WEBGPU_STOP_RE
    );

    // Case 2e: Reopen with default off (null), then request 0.2 ms -> clear config error naming both values.
    await releaseNodeWebGPU();
    const openedOff = await ensureNodeWebGPUAvailable({
      providerOptions: makeFakeWebGpuProviderOptions('webgpu'),
    });
    assert.equal(openedOff.ok, true);
    assert.deepEqual(getNodeWebGpuPollThrottleState(), { active: false, intervalMs: 0, reason: 'disabled' });

    await assert.rejects(
      () => nodeDoppler.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
        runtimeConfig: { shared: { tooling: { nodeWebGpuPollIntervalMs: 0.2 } } },
      }),
      (err) => {
        assert.equal(err.code, 'DOPPLER_CONFIG_INVALID');
        assert.match(err.message, /0\.2 ms/);
        assert.match(err.message, /off \(0\)/);
        assert.match(err.message, /per process.*first load/i);
        return true;
      }
    );
  } finally {
    resetRuntimeConfig();
    await releaseNodeWebGPU();
    restoreGlobals(saved);
    if (savedEnv === undefined) delete process.env.DOPPLER_NODE_WEBGPU_MODULE;
    else process.env.DOPPLER_NODE_WEBGPU_MODULE = savedEnv;
  }
});

test('public load rejects nodeWebGpuPollIntervalMs when host supplies navigator.gpu, non-webgpu provider is used, or running in browser', async () => {
  const saved = snapshotGlobals();
  const savedEnv = process.env.DOPPLER_NODE_WEBGPU_MODULE;
  delete process.env.DOPPLER_NODE_WEBGPU_MODULE;
  resetRuntimeConfig();
  await releaseNodeWebGPU();

  try {
    // Case 3a: Host program brought its own navigator.gpu.
    Object.defineProperty(globalThis, 'navigator', {
      value: { gpu: { marker: 'host-provided-gpu' } },
      configurable: true,
    });
    await assert.rejects(
      () => nodeDoppler.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
        runtimeConfig: { shared: { tooling: { nodeWebGpuPollIntervalMs: 0.2 } } },
      }),
      (err) => {
        assert.equal(err.code, 'DOPPLER_CONFIG_INVALID');
        assert.match(err.message, /already provided by the host program/);
        return true;
      }
    );
    // Unset or null/0 still passes with host-provided navigator.gpu.
    await assert.rejects(
      () => nodeDoppler.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
      }),
      POST_WEBGPU_STOP_RE
    );

    // Case 3b: Browser surface rejects positive nodeWebGpuPollIntervalMs (explicit and global).
    await assert.rejects(
      () => browserDoppler.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
        runtimeConfig: { shared: { tooling: { nodeWebGpuPollIntervalMs: 0.2 } } },
      }),
      (err) => {
        assert.equal(err.code, 'DOPPLER_CONFIG_INVALID');
        assert.match(err.message, /Node-only.*browser/i);
        return true;
      }
    );
    setRuntimeConfig({ shared: { tooling: { nodeWebGpuPollIntervalMs: 0.05 } } });
    await assert.rejects(
      () => browserDoppler.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
      }),
      (err) => {
        assert.equal(err.code, 'DOPPLER_CONFIG_INVALID');
        assert.match(err.message, /Node-only.*browser/i);
        return true;
      }
    );
    resetRuntimeConfig();
    await assert.rejects(
      () => browserDoppler.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
        runtimeConfig: { shared: { tooling: { nodeWebGpuPollIntervalMs: 0 } } },
      }),
      POST_WEBGPU_STOP_RE
    );

    // Case 3c: Non-webgpu Node provider via DOPPLER_NODE_WEBGPU_MODULE rejects positive option and cleans up.
    Reflect.deleteProperty(globalThis, 'navigator');
    process.env.DOPPLER_NODE_WEBGPU_MODULE = FAKE_DAWN_PROVIDER_URL;
    await assert.rejects(
      () => nodeDoppler.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
        runtimeConfig: { shared: { tooling: { nodeWebGpuPollIntervalMs: 0.2 } } },
      }),
      (err) => {
        assert.equal(err.code, 'DOPPLER_CONFIG_INVALID');
        assert.match(err.message, /only supported when Doppler opens Node's "webgpu" provider/);
        return true;
      }
    );
    assert.equal(getNodeWebGpuPollThrottleState(), null);

    // Opening that non-webgpu provider without the option succeeds, then a later load asking for 0.2 rejects.
    await assert.rejects(
      () => nodeDoppler.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
      }),
      POST_WEBGPU_STOP_RE
    );
    await assert.rejects(
      () => nodeDoppler.load(STOP_AFTER_WEBGPU_SOURCE, {
        resolutionPolicy: STOP_AFTER_WEBGPU_POLICY,
        runtimeConfig: { shared: { tooling: { nodeWebGpuPollIntervalMs: 0.2 } } },
      }),
      (err) => {
        assert.equal(err.code, 'DOPPLER_CONFIG_INVALID');
        assert.match(err.message, /active provider/);
        return true;
      }
    );
  } finally {
    resetRuntimeConfig();
    await releaseNodeWebGPU();
    restoreGlobals(saved);
    if (savedEnv === undefined) delete process.env.DOPPLER_NODE_WEBGPU_MODULE;
    else process.env.DOPPLER_NODE_WEBGPU_MODULE = savedEnv;
  }
});

test('opening webgpu with explicit nodeWebGpuPollIntervalMs rejects when globalThis.setImmediate is non-writable', async () => {
  const saved = snapshotGlobals();
  const savedSetImmediateDesc = Object.getOwnPropertyDescriptor(globalThis, 'setImmediate');
  resetRuntimeConfig();
  await releaseNodeWebGPU();
  Reflect.deleteProperty(globalThis, 'navigator');

  try {
    Object.defineProperty(globalThis, 'setImmediate', {
      value: globalThis.setImmediate,
      writable: false,
      configurable: true,
    });
    await assert.rejects(
      () => ensureNodeWebGPUAvailable({
        providerOptions: makeFakeWebGpuProviderOptions('webgpu'),
        runtimeConfig: { shared: { tooling: { nodeWebGpuPollIntervalMs: 0.2 } } },
      }),
      (err) => {
        assert.equal(err.code, 'DOPPLER_CONFIG_INVALID');
        assert.match(err.message, /globalThis\.setImmediate is not writable/);
        return true;
      }
    );
    assert.equal(getNodeWebGpuPollThrottleState(), null);
  } finally {
    if (savedSetImmediateDesc) {
      Object.defineProperty(globalThis, 'setImmediate', savedSetImmediateDesc);
    }
    resetRuntimeConfig();
    await releaseNodeWebGPU();
    restoreGlobals(saved);
  }
});
