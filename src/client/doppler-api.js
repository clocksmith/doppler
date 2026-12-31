import { createDefaultNodeLoadProgressLogger } from './runtime/model-source.js';
import { createDopplerRuntimeService } from './model-host/index.js';
import { isNodeRuntime } from '../storage/runtime-env.js';
import { getRuntimeConfig } from '../config/runtime.js';
import { assertNodeWebGpuPollIntervalUnsupportedInBrowser } from '../config/param-validator.js';
import { createFetchCapsuleArtifactStore } from './runtime/fetch-capsule-artifact-store.js';
import { fetchCapsuleMetadata } from './runtime/capsule-acquisition.js';

async function ensureWebGPUAvailable(options = {}) {
  const runtimeConfig = options?.runtimeConfig ?? null;
  if (isNodeRuntime()) {
    const { ensureNodeWebGPUAvailable } = await import('../tooling/node-webgpu.js');
    const status = await ensureNodeWebGPUAvailable({ runtimeConfig });
    if (status.ok) {
      return;
    }
  } else {
    assertNodeWebGpuPollIntervalUnsupportedInBrowser(runtimeConfig, getRuntimeConfig());
    if (typeof globalThis.navigator !== 'undefined' && globalThis.navigator?.gpu) {
      return;
    }
  }
  throw new Error('WebGPU is unavailable. Install a Node WebGPU provider or run in a WebGPU-capable browser.');
}

async function resolveCapsuleInput(capsuleSource, options = {}) {
  if (capsuleSource && typeof capsuleSource === 'object') {
    if (!options.artifactStore) {
      throw new Error('doppler.openCapsule(capsuleObject) requires options.artifactStore.');
    }
    return { capsule: capsuleSource, artifactStore: options.artifactStore };
  }
  if (typeof capsuleSource !== 'string' || !capsuleSource.trim()) {
    throw new Error('doppler.openCapsule() requires a Capsule object, path, or URL.');
  }
  let parsedUrl = null;
  try {
    parsedUrl = new URL(capsuleSource);
  } catch {
    parsedUrl = null;
  }
  if (parsedUrl && parsedUrl.protocol !== 'file:') {
    return { capsule: await fetchCapsuleMetadata(parsedUrl.href, options), artifactStore: options.artifactStore ?? createFetchCapsuleArtifactStore(parsedUrl.href) };
  }
  if (!isNodeRuntime()) throw new Error('Browser doppler.openCapsule() requires an HTTP(S) Capsule URL.');
  const [{ fileURLToPath }, pathModule, { loadCapsule }, { createNodeCapsuleArtifactStore }] = await Promise.all([
    import('node:url'),
    import('node:path'),
    import('../tooling/capsule.js'),
    import('../tooling/node-capsule-artifact-store.js'),
  ]);
  const capsulePath = parsedUrl?.protocol === 'file:'
    ? fileURLToPath(parsedUrl)
    : pathModule.resolve(capsuleSource);
  return {
    capsule: await loadCapsule(capsulePath, { signal: options.signal }),
    artifactStore: options.artifactStore ?? createNodeCapsuleArtifactStore(capsulePath),
  };
}

const runtime = createDopplerRuntimeService({
  ensureWebGPUAvailable,
  defaultLoadProgressLogger: createDefaultNodeLoadProgressLogger(),
  resolveCapsuleInput,
});

export const doppler = runtime.doppler;
export const getCachedModel = runtime.getCachedModel;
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
export { GENERATION_CONTRACT, GenerationError, resolveGenerationOptions, validateGenerationInput } from '../config/generation-contract.js';
