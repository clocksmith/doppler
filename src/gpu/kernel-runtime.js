

import { prewarmKernels } from './kernels/kernel-prewarm.js';
import { clearKernelCaches } from './kernels/kernel-cache-lifecycle.js';
import { getRuntimeConfig } from '../config/runtime.js';


/** @type {typeof import('./kernel-runtime.js').prepareKernelRuntime} */
export async function prepareKernelRuntime(
  options = {}
) {
  const kernelWarmup = getRuntimeConfig().shared?.kernelWarmup;
  if (!kernelWarmup) {
    throw new Error('runtime.shared.kernelWarmup is required but missing from resolved config');
  }
  const {
    prewarm = kernelWarmup.prewarm,
    prewarmMode = kernelWarmup.prewarmMode,
    clearCaches = false,
  } = options;

  if (clearCaches) {
    clearKernelCaches();
  }

  let warmed = false;
  if (prewarm) {
    await prewarmKernels({ mode: prewarmMode });
    warmed = true;
  }

  return { warmed };
}
