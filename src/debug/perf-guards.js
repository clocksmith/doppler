import { log } from './log.js';
import { trace } from './trace.js';
import { DEFAULT_PERF_GUARDS_CONFIG } from "../config/schema/runtime/debug.schema.js";

let config = { ...DEFAULT_PERF_GUARDS_CONFIG };


let counters = {
  submits: 0,
  allocations: 0,
  readbacks: 0,
  startTime: 0,
};


/** @type {typeof import('./perf-guards.js').configurePerfGuards} */
export function configurePerfGuards(newConfig) {
  config = { ...config, ...newConfig };
}


export function getPerfConfig() {
  return config;
}


export function trackSubmit() {
  if (config.trackSubmitCount) {
    counters.submits++;
    if (config.logExpensiveOps) {
      trace.perf(`PerfGuard: Submit #${counters.submits}`);
    }
  }
}


/** @type {typeof import('./perf-guards.js').trackAllocation} */
export function trackAllocation(size, label) {
  if (config.trackAllocations) {
    counters.allocations++;
    if (config.logExpensiveOps) {
      trace.buffers(`PerfGuard: Allocation #${counters.allocations}: ${size} bytes (${label || 'unlabeled'})`);
    }
  }
}


/** @type {typeof import('./perf-guards.js').allowReadback} */
export function allowReadback(reason, count = 1) {
  if (!config.allowGPUReadback) {
    const message = `PerfGuard: GPU readback blocked: ${reason || 'unknown reason'}`;
    if (config.strictMode) {
      throw new Error(message);
    }
    if (config.logExpensiveOps) {
      log.warn('PerfGuard', message);
    }
    return false;
  }

  if (config.trackSubmitCount) {
    const increment = Number.isFinite(count) ? Math.max(0, Math.floor(count)) : 1;
    if (increment > 0) {
      counters.readbacks += increment;
    }
    if (config.logExpensiveOps) {
      trace.perf(`PerfGuard: Readback #${counters.readbacks}: ${reason || 'unknown'} (${count})`);
    }
  }

  return true;
}


