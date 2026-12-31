import { createDefaultNodeLoadProgressLogger } from './runtime/model-source.js';
import { createDopplerRuntimeService } from './model-host/index.js';
import { getRuntimeConfig } from '../config/runtime.js';
import { assertNodeWebGpuPollIntervalUnsupportedInBrowser } from '../config/param-validator.js';
import { createFetchCapsuleArtifactStore } from './runtime/fetch-capsule-artifact-store.js';
import { fetchCapsuleMetadata } from './runtime/capsule-acquisition.js';

async function ensureWebGPUAvailable(options = {}) {
  assertNodeWebGpuPollIntervalUnsupportedInBrowser(options?.runtimeConfig ?? null, getRuntimeConfig());
  if (typeof globalThis.navigator !== 'undefined' && globalThis.navigator?.gpu) {
    return;
  }
  throw new Error('WebGPU is unavailable. Run in a WebGPU-capable browser.');
}

async function resolveCapsuleInput(capsuleSource, options = {}) {
  if (capsuleSource && typeof capsuleSource === 'object') {
    if (!options.artifactStore) {
      throw new Error('doppler.openCapsule(capsuleObject) requires options.artifactStore.');
    }
    return { capsule: capsuleSource, artifactStore: options.artifactStore };
  }
  if (typeof capsuleSource !== 'string' || !capsuleSource.trim()) {
    throw new Error('doppler.openCapsule() requires a Capsule object or HTTP(S) URL.');
  }
  const parsedUrl = new URL(capsuleSource, globalThis.location?.href);
  if (parsedUrl.protocol !== 'http:' && parsedUrl.protocol !== 'https:') {
    throw new Error('Browser doppler.openCapsule() requires an HTTP(S) Capsule URL.');
  }
  const capsuleUrl = parsedUrl.href;
  return { capsule: await fetchCapsuleMetadata(capsuleUrl, options), artifactStore: options.artifactStore ?? createFetchCapsuleArtifactStore(capsuleUrl) };
}

const runtime = createDopplerRuntimeService({
  ensureWebGPUAvailable,
  defaultLoadProgressLogger: null,
  resolveCapsuleInput,
});

export const doppler = runtime.doppler;
export const load = runtime.load;
export const open = runtime.open;
export const openCapsule = runtime.openCapsule;
export const generate = runtime.generate;
export const clearModelCache = runtime.clearModelCache;
export { createDefaultNodeLoadProgressLogger };

export function resolveLoadProgressHandlers(options = {}) {
  return runtime.resolveLoadProgressHandlers(options);
}

export default doppler;
