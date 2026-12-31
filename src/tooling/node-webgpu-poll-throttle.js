// Synchronously scoped fine polling throttle for Node's `webgpu` (Dawn) provider.
//
// Dawn's `AsyncRunner::ScheduleProcessEvents` (src/dawn/node/binding/AsyncRunner.cpp)
// calls `globalThis.setImmediate(Napi::Function::New(...))` on every poll tick while
// any async GPU op is pending, creating ~10.5 MB of V8 Old-Space garbage per 55 ms
// wait and triggering ~300 ms Mark-Compact + N-API finalizer stalls.
//
// Installs own-property wrappers ONLY on objects created through Doppler's owned
// `webgpu` session (leaving other `webgpu` users untouched by construction), swaps
// `globalThis.setImmediate` synchronously around each native entry call and each
// throttled Dawn tick (restoring immediately in `finally`), and spins in pure JS via
// `node:timers` `setImmediate` (one reused closure per interval, zero `setTimeout`
// dependency, immune to Windows's 16 ms timer floor and host fake timers, no `unref`).

import { setImmediate as nodeSetImmediate } from 'node:timers';
import { log } from '../debug/index.js';

const MAP_USAGE_MASK = 0x0003; // GPUBufferUsage.MAP_READ (1) | MAP_WRITE (2)

/**
 * @typedef {import('./node-webgpu-poll-throttle.js').NodeWebGpuPollThrottleHandle} NodeWebGpuPollThrottleHandle
 * @typedef {import('./node-webgpu-poll-throttle.js').NodeWebGpuPollThrottleOptions} NodeWebGpuPollThrottleOptions
 */

/** @param {unknown} targetGlobal */
function isGlobalSetImmediateWritable(targetGlobal) {
  if (!targetGlobal || typeof targetGlobal !== 'object') return false;
  const desc = Object.getOwnPropertyDescriptor(targetGlobal, 'setImmediate');
  if (!desc) return Object.isExtensible(targetGlobal);
  return !desc.get && !desc.set && desc.writable === true;
}

/**
 * @param {unknown} cb
 * @param {number} extraArgCount
 */
function isDawnNativePollCallback(cb, extraArgCount) {
  if (typeof cb !== 'function' || extraArgCount !== 0 || cb.name !== '') return false;
  try {
    return Function.prototype.toString.call(cb).includes('[native code]');
  } catch {
    return false;
  }
}

/**
 * @param {NodeWebGpuPollThrottleOptions} [options]
 * @returns {NodeWebGpuPollThrottleHandle}
 */
export function installNodeWebGpuPollThrottle(options = { gpu: null }) {
  const {
    gpu = null,
    adapter = null,
    intervalMs = null,
    targetGlobal = globalThis,
    scheduleImmediate = nodeSetImmediate,
    nowMs = () => performance.now(),
  } = options ?? {};

  if (typeof intervalMs !== 'number' || !Number.isFinite(intervalMs) || intervalMs <= 0) {
    return { active: false, intervalMs: 0, reason: 'disabled', uninstall() {} };
  }
  if (!gpu || typeof gpu !== 'object') {
    return { active: false, intervalMs, reason: 'missing-gpu', uninstall() {} };
  }
  if (!isGlobalSetImmediateWritable(targetGlobal)) {
    log.warn('NodeWebGPU', 'globalThis.setImmediate is not writable; skipping Node WebGPU polling throttle.');
    return { active: false, intervalMs, reason: 'global-not-writable', uninstall() {} };
  }

  const mutableGlobal = /** @type {Record<string, unknown>} */ (targetGlobal);
  const pollIntervalMs = intervalMs;
  let active = true;
  let swapDepth = 0;
  /** @type {unknown} */
  let savedSetImmediate = null;
  /** @type {Array<{ obj: Record<string, unknown>, key: string, wrapper: Function }>} */
  const rootWrappers = [];

  /**
   * @param {(...args: unknown[]) => void} cb
   * @param {...unknown} rest
   */
  function scopedSetImmediate(cb, ...rest) {
    const fallback = typeof savedSetImmediate === 'function'
      ? /** @type {(...args: unknown[]) => unknown} */ (savedSetImmediate)
      : scheduleImmediate;
    if (!active || !isDawnNativePollCallback(cb, rest.length)) {
      return fallback(cb, ...rest);
    }
    // Single mechanism for all intervals: spin in pure JS with one reused closure
    // per interval via node:timers setImmediate (ref'd, no unref), calling Dawn
    // only once `due` elapses.
    const due = nowMs() + pollIntervalMs;
    const spin = () => {
      if (!active || nowMs() >= due) {
        withScopedSetImmediateSwap(() => cb());
        return;
      }
      scheduleImmediate(spin);
    };
    return scheduleImmediate(spin);
  }

  /**
   * @template T
   * @param {() => T} fn
   * @returns {T}
   */
  function withScopedSetImmediateSwap(fn) {
    if (!active) return fn();
    if (swapDepth === 0) {
      savedSetImmediate = mutableGlobal.setImmediate;
      mutableGlobal.setImmediate = scopedSetImmediate;
    }
    swapDepth += 1;
    try {
      return fn();
    } finally {
      swapDepth -= 1;
      if (swapDepth === 0) {
        if (mutableGlobal.setImmediate === scopedSetImmediate) {
          mutableGlobal.setImmediate = savedSetImmediate;
        }
        savedSetImmediate = null;
      }
    }
  }

  /**
   * @param {unknown} target
   * @param {string} key
   * @param {((value: object) => void) | null} [onResolved]
   * @param {boolean} [recordForUninstall]
   */
  function wrapOwnAsync(target, key, onResolved = null, recordForUninstall = false) {
    if (!target || typeof target !== 'object') return;
    const obj = /** @type {Record<string, unknown>} */ (target);
    const orig = obj[key];
    if (typeof orig !== 'function') return;
    const wrapper = /** @this {unknown} */ function dopplerScopedPollMethod(/** @type {unknown[]} */ ...args) {
      if (!active) return orig.apply(this, args);
      const res = withScopedSetImmediateSwap(() => orig.apply(this, args));
      if (onResolved && res && typeof res.then === 'function') {
        return res.then((/** @type {unknown} */ value) => {
          if (active && value && typeof value === 'object') onResolved(value);
          return value;
        });
      }
      return res;
    };
    try {
      obj[key] = wrapper;
      if (recordForUninstall) rootWrappers.push({ obj, key, wrapper });
    } catch {
      // Non-extensible or read-only instance; leave untouched.
    }
  }

  /** @param {unknown} device */
  function wrapDevice(device) {
    if (!device || typeof device !== 'object') return;
    const dev = /** @type {Record<string, unknown>} */ (device);
    if (dev.queue) wrapOwnAsync(dev.queue, 'onSubmittedWorkDone');
    wrapOwnAsync(dev, 'createComputePipelineAsync');
    wrapOwnAsync(dev, 'createRenderPipelineAsync');
    wrapOwnAsync(dev, 'popErrorScope');

    const origCreateBuffer = dev.createBuffer;
    if (typeof origCreateBuffer === 'function') {
      try {
        dev.createBuffer = /** @this {unknown} */ function dopplerScopedCreateBuffer(/** @type {unknown[]} */ ...args) {
          const buf = origCreateBuffer.apply(this, args);
          if (active && buf && typeof buf === 'object') {
            const desc = /** @type {{ usage?: unknown } | undefined} */ (args[0]);
            const bufRec = /** @type {{ usage?: unknown }} */ (buf);
            const usage = typeof desc?.usage === 'number'
              ? desc.usage
              : (typeof bufRec.usage === 'number' ? bufRec.usage : null);
            if (usage === null || (usage & MAP_USAGE_MASK) !== 0) {
              wrapOwnAsync(buf, 'mapAsync');
            }
          }
          return buf;
        };
      } catch {
        // Leave untouched if non-writable.
      }
    }

    const origCreateShaderModule = dev.createShaderModule;
    if (typeof origCreateShaderModule === 'function') {
      try {
        dev.createShaderModule = /** @this {unknown} */ function dopplerScopedCreateShaderModule(/** @type {unknown[]} */ ...args) {
          const mod = origCreateShaderModule.apply(this, args);
          if (active && mod && typeof mod === 'object') {
            wrapOwnAsync(mod, 'getCompilationInfo');
          }
          return mod;
        };
      } catch {
        // Leave untouched if non-writable.
      }
    }
  }

  /** @param {unknown} targetAdapter @param {boolean} [recordForUninstall] */
  function wrapAdapter(targetAdapter, recordForUninstall = false) {
    wrapOwnAsync(targetAdapter, 'requestDevice', wrapDevice, recordForUninstall);
  }

  wrapOwnAsync(gpu, 'requestAdapter', (resolved) => wrapAdapter(resolved, false), true);
  if (adapter) wrapAdapter(adapter, true);

  return {
    active: true,
    intervalMs: pollIntervalMs,
    reason: 'active',
    uninstall() {
      if (!active) return;
      active = false;
      for (let i = rootWrappers.length - 1; i >= 0; i -= 1) {
        const rec = rootWrappers[i];
        try {
          if (rec.obj[rec.key] === rec.wrapper) delete rec.obj[rec.key];
        } catch {
          // Best-effort cleanup on close.
        }
      }
      rootWrappers.length = 0;
    },
  };
}
