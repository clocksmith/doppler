import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';

const hostURL = new URL('../../src/client/model-host/index.js?evict-all-test', import.meta.url).href;
const fixture = globalThis.__dopplerEvictAllFixture = {
  unloadErrors: new Map(),
  unloaded: [],
  created: [],
  gate: null,
};

const stubs = {
  '../../inference/pipelines/text.js': `
    export async function createPipeline(manifest) {
      globalThis.__dopplerEvictAllFixture.created.push(manifest.modelId);
      await globalThis.__dopplerEvictAllFixture.gate;
      return {
        modelId: manifest.modelId,
        async unload() {
          globalThis.__dopplerEvictAllFixture.unloaded.push(manifest.modelId);
          const err = globalThis.__dopplerEvictAllFixture.unloadErrors.get(manifest.modelId);
          if (err) throw err;
        },
      };
    }
  `,
  '../../gpu/device.js': `
    export async function initDevice() { return { label: 'stub-device' }; }
    export function getKernelCapabilities() { return {}; }
    export function getPlatformConfig() { return null; }
  `,
  './model-session.js': `
    export function assertSupportedGenerationOptions() {}
    export function createModelHandle(pipeline) {
      let loaded = true;
      return {
        get loaded() { return loaded; },
        async generateText() { return pipeline.modelId; },
        async unload() { loaded = false; return pipeline.unload(); },
      };
    }
  `,
  '../runtime/model-source.js': `
    export function createDefaultNodeLoadProgressLogger() { return null; }
    export async function fetchManifestPayloadFromBaseUrl() { throw new Error('unused'); }
    export function assertRegistryManifest() {}
    export function resolveManifestArtifactSource(m) { return { manifest: m, storageContext: {} }; }
    export function resolveLoadProgressHandlers() { return { userProgress: null, pipelineProgress: null }; }
    export async function resolveModelSource(model) {
      const id = typeof model === 'string' ? model : model.modelId;
      return { modelId: id, baseUrl: model?.url ?? null, source: 'stub', manifest: { modelId: id, architecture: {} }, manifestText: JSON.stringify({ modelId: id }) };
    }
    export async function sha256ManifestText(text) { return 'sha256:' + '0'.repeat(64); }
  `,
  '../../loader/embedding-limit-preflight.js': 'export function resolveManifestGpuResidentEmbeddingLimitError() { return null; }',
  '../../config/revocation-policy.js': 'export async function assertBundledResolutionNotRevoked() { return null; }',
  '../../config/initial-execution-identity.js': 'export function resolveProgramLoadRuntimeConfig(cfg) { return cfg || {}; }',
};

const hooks = registerHooks({
  resolve(specifier, context, next) {
    if (context.parentURL === hostURL && stubs[specifier]) {
      return { url: `data:text/javascript,${encodeURIComponent(stubs[specifier])}`, shortCircuit: true };
    }
    return next(specifier, context);
  },
});

try {
  const { createDopplerRuntimeService } = await import(hostURL);
  const service = createDopplerRuntimeService({ ensureWebGPUAvailable: async () => {} });

  // Single unload failure: all cached models still unload and the single error is rethrown.
  const errA = new Error('unload A failed');
  fixture.unloadErrors.set('model-a', errA);
  await service.doppler.text('hi', { model: 'model-a' });
  await service.doppler.text('hi', { model: 'model-b' });
  await assert.rejects(service.doppler.evictAll(), (error) => error === errA);
  assert.deepEqual(fixture.unloaded.sort(), ['model-a', 'model-b']);

  // Multiple unload failures: all cached models still unload and an AggregateError carries every cause.
  fixture.unloaded.length = 0;
  fixture.unloadErrors.clear();
  const err1 = new Error('unload 1 failed');
  const err2 = new Error('unload 2 failed');
  fixture.unloadErrors.set('model-1', err1);
  fixture.unloadErrors.set('model-2', err2);
  await service.doppler.text('hi', { model: 'model-1' });
  await service.doppler.text('hi', { model: 'model-2' });
  await assert.rejects(
    service.doppler.evictAll(),
    (error) => error instanceof AggregateError && error.errors.includes(err1) && error.errors.includes(err2),
  );
  assert.deepEqual(fixture.unloaded.sort(), ['model-1', 'model-2']);

  // One ID from two places is two models: the second place is loaded, not answered from the first.
  fixture.unloaded.length = 0;
  fixture.unloadErrors.clear();
  fixture.created.length = 0;
  await service.doppler.text('hi', { model: { modelId: 'model-s', url: 'https://a.invalid/model-s' } });
  await service.doppler.text('hi', { model: { modelId: 'model-s', url: 'https://b.invalid/model-s' } });
  await service.doppler.text('hi', { model: { modelId: 'model-s', url: 'https://a.invalid/model-s' } });
  assert.deepEqual(fixture.created, ['model-s', 'model-s']);
  await service.doppler.evictAll();
  assert.deepEqual(fixture.unloaded, ['model-s', 'model-s']);

  // A model still loading when it is evicted is unloaded once the load ends, not left resident.
  for (const evict of [() => service.doppler.evict('model-late'), () => service.doppler.evictAll()]) {
    fixture.unloaded.length = 0;
    let open;
    fixture.gate = new Promise((resolve) => { open = resolve; });
    const loading = service.doppler.text('hi', { model: 'model-late' });
    await new Promise((resolve) => setTimeout(resolve, 10));
    const evicting = evict();
    fixture.gate = null;
    open();
    await Promise.all([loading, evicting]);
    assert.deepEqual(fixture.unloaded, ['model-late']);
    assert.equal(await service.doppler.evict('model-late'), false);
  }
} finally {
  hooks.deregister();
  delete globalThis.__dopplerEvictAllFixture;
}

console.log('evict-all-unload-errors.test: ok');
