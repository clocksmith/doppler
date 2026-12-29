

import { initDevice, getDevice, getKernelCapabilities } from '../gpu/device.js';
import { parseManifest, getExpectedShardHash } from '../formats/rdrr/index.js';
import { createPipeline } from '../inference/pipelines/text.js';
import { createNodeFileShardStorageContext } from '../inference/pipelines/text/init.js';
import { finalizePipelineStorageTelemetry } from '../inference/pipelines/text/loading/pipeline-load-timing.js';
import { createHttpArtifactStorageContext } from '../storage/artifact-storage-context.js';
import { resolveManifestArtifactSource, sha256ManifestText } from '../client/runtime/model-source.js';
import { log as debugLog } from '../debug/index.js';
import { getRuntimeConfig, setRuntimeConfig } from '../config/runtime.js';
import { loadDistributionModule } from './distribution-shard-transport.js';

let hotSwapManifestModulePromise = null;
let hotSwapRuntimeModulePromise = null;
let intentBundleModulePromise = null;

async function loadHotSwapManifestModule() {
  hotSwapManifestModulePromise ??= import('../experimental/hotswap/manifest.js');
  return hotSwapManifestModulePromise;
}

async function loadHotSwapRuntimeModule() {
  hotSwapRuntimeModulePromise ??= import('../experimental/hotswap/runtime.js');
  return hotSwapRuntimeModulePromise;
}

async function loadIntentBundleModule() {
  intentBundleModulePromise ??= import('../experimental/hotswap/intent-bundle.js');
  return intentBundleModulePromise;
}



// ============================================================================
// Model Discovery
// ============================================================================


export async function discoverModels(
  fallbackModels
) {
  try {
    const resp = await fetch('/models/catalog.json');
    if (resp.ok) {
      const payload = await resp.json();
      const catalogModels = Array.isArray(payload.models) ? payload.models : [];
      if (catalogModels.length > 0) {
        return catalogModels.map((m) => ({
          id: m.modelId || m.id || 'unknown',
          name: m.label || m.name || m.modelId || 'Unknown',
          ...m,
        }));
      }
    }
  } catch (e) {}

  if (Array.isArray(fallbackModels) && fallbackModels.length > 0) {
    return fallbackModels.map((id) => ({ id, name: id }));
  }

  throw new Error('discoverModels: failed to fetch /models/catalog.json and no explicit fallback model list was provided.');
}

// ============================================================================
// URL Parameter Parsing
// ============================================================================


export function parseRuntimeOverridesFromURL(searchParams) {
  const query = typeof globalThis.location !== 'undefined' ? globalThis.location.search : '';
  const params = searchParams || new URLSearchParams(query);

  
  const runtime = {};

  // Runtime config (full or partial)
  const runtimeConfigRaw = params.get('runtimeConfig');
  if (runtimeConfigRaw) {
    try {
      const parsed = JSON.parse(runtimeConfigRaw);
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        throw new Error('runtimeConfig must be a JSON object');
      }
      runtime.runtimeConfig = parsed;
    } catch (e) {
      throw new Error(`Failed to parse runtimeConfig URL parameter: ${e?.message}`);
    }
  }

  // Config chain (for debugging)
  const configChainRaw = params.get('configChain');
  if (configChainRaw) {
    try {
      const parsed = JSON.parse(configChainRaw);
      if (!Array.isArray(parsed) || parsed.some((entry) => typeof entry !== 'string' || !entry.trim())) {
        throw new Error('configChain must be an array of non-empty strings');
      }
      runtime.configChain = parsed;
      debugLog.info('TestHarness', `Config chain: ${parsed.join(' -> ')}`);
    } catch (e) {
      throw new Error(`Failed to parse configChain URL parameter: ${e?.message}`);
    }
  }

  return runtime;
}

// ============================================================================
// Shard Loading
// ============================================================================

function buildManifestVersionSet(manifest) {
  if (!manifest || typeof manifest !== 'object') return 'manifest:invalid';
  const shards = Array.isArray(manifest.shards)
    ? manifest.shards.map((shard, index) => ({
      index,
      filename: shard?.filename ?? null,
      size: shard?.size ?? null,
      hash: shard?.hash ?? null,
    }))
    : [];
  const payload = {
    modelId: manifest.modelId ?? null,
    version: manifest.version ?? null,
    hashAlgorithm: manifest.hashAlgorithm ?? null,
    tensorCount: manifest.tensorCount ?? null,
    totalSize: manifest.totalSize ?? null,
    shards,
  };
  return JSON.stringify(payload);
}

function toShardBytes(buffer, shardIndex) {
  if (buffer instanceof ArrayBuffer) {
    return new Uint8Array(buffer);
  }
  if (ArrayBuffer.isView(buffer)) {
    const view = buffer;
    return new Uint8Array(view.buffer, view.byteOffset, view.byteLength);
  }
  throw new Error(`Shard ${shardIndex} did not return an in-memory buffer`);
}

function createInitializationPhaseError(error, phase, context = {}) {
  const message = error?.message || String(error);
  const wrapped = new Error(
    `Inference initialization phase "${phase}" failed: ${message}`,
    error instanceof Error ? { cause: error } : undefined
  );
  wrapped.name = error?.name || 'Error';
  if (error?.code !== undefined) {
    wrapped.code = error.code;
  }
  wrapped.details = {
    ...(error?.details && typeof error.details === 'object' ? error.details : {}),
    initializationPhase: phase,
    ...context,
  };
  return wrapped;
}

async function withInitializationPhase(phase, context, run) {
  try {
    return await run();
  } catch (error) {
    if (error?.details?.initializationPhase) {
      throw error;
    }
    throw createInitializationPhaseError(error, phase, context);
  }
}


function createHttpShardLoader(baseUrl, manifest, log) {
  const algorithm = manifest.hashAlgorithm;
  if (!algorithm) {
    throw new Error('Manifest missing hashAlgorithm for shard delivery.');
  }

  const runtimeConfig = getRuntimeConfig();
  const distributionConfig = runtimeConfig.loading?.distribution || {};
  const totalShards = manifest.shards?.length || 0;
  const requiredEncoding = distributionConfig.requiredContentEncoding ?? null;
  const manifestVersionSet = buildManifestVersionSet(manifest);
  const shardCache = new Map();
  const pendingLoads = new Map();
  let shardsLoaded = 0;
  let totalBytesLoaded = 0;
  const loadStartTime = Date.now();

  return async ( idx) => {
    const shard = manifest.shards[idx];
    if (!shard) {
      throw new Error(`No shard at index ${idx}`);
    }

    // Return cached shard if already loaded
    if (shardCache.has(idx)) {
      return  (shardCache.get(idx));
    }

    // Wait for pending load if one is in progress (avoid duplicate fetches)
    if (pendingLoads.has(idx)) {
      return  (pendingLoads.get(idx));
    }

    // Start new load and track it as pending
    const loadPromise = (async () => {
      try {
        const { downloadShard: downloadShardFromDistribution } = await loadDistributionModule();
        const result = await downloadShardFromDistribution(baseUrl, idx, shard, {
          distributionConfig,
          algorithm,
          requiredEncoding,
          expectedHash: getExpectedShardHash(shard, algorithm) || null,
          expectedSize: Number.isFinite(shard.size) ? Math.floor(shard.size) : null,
          expectedManifestVersionSet: manifestVersionSet,
          writeToStore: false,
          enableSourceCache: true,
        });

        const data = toShardBytes(result.buffer, idx);
        shardCache.set(idx, data);
        shardsLoaded++;
        totalBytesLoaded += data.byteLength;

        // Note: Individual shard progress is now reported through pipeline onProgress callback
        // to avoid noisy duplicate logging. Log summary only when all shards loaded.
        if (log && shardsLoaded === totalShards) {
          const totalElapsed = (Date.now() - loadStartTime) / 1000;
          const avgSpeed = totalElapsed > 0 ? totalBytesLoaded / totalElapsed : 0;
          log(`All ${totalShards} shards loaded: ${(totalBytesLoaded / 1024 / 1024).toFixed(1)}MB in ${totalElapsed.toFixed(1)}s (${(avgSpeed / 1024 / 1024).toFixed(0)} MB/s avg)`);
        }

        return data;
      } finally {
        pendingLoads.delete(idx);
      }
    })();

    pendingLoads.set(idx, loadPromise);
    return loadPromise;
  };
}

export function createHarnessShardStorageContext(modelUrl, manifest, log, options = {}) {
  const runtimeConfig = getRuntimeConfig();
  // The harness carries the resolved loading policy into every context it creates.
  const nodeFileStorageContext = createNodeFileShardStorageContext(modelUrl, manifest, {
    verifyHashes: runtimeConfig?.loading?.shardCache?.verifyHashes === true,
    verificationBufferBytes: runtimeConfig?.loading?.shardCache?.verificationBufferBytes,
    retainedVerifiedBytes: runtimeConfig?.loading?.shardCache?.retainedVerifiedBytes,
    retainedReadAhead: runtimeConfig?.loading?.shardCache?.retainedReadAhead,
  });
  if (nodeFileStorageContext) {
    return nodeFileStorageContext;
  }
  const sourceOrder = runtimeConfig?.loading?.distribution?.sourceOrder;
  const httpOnly = Array.isArray(sourceOrder)
    && sourceOrder.length === 1
    && String(sourceOrder[0]).trim().toLowerCase() === 'http';
  const explicitHttpLoadMode = String(options.loadMode ?? '').trim().toLowerCase() === 'http';
  if (explicitHttpLoadMode || httpOnly) {
    const httpContext = createHttpArtifactStorageContext(modelUrl, manifest, {
      verifyHashes: runtimeConfig?.loading?.shardCache?.verifyHashes === true,
      rangeCacheBlockBytes: runtimeConfig?.loading?.shardCache?.rangeCacheBlockBytes,
      rangeCacheMaxBytes: runtimeConfig?.loading?.shardCache?.rangeCacheMaxBytes,
      rangeCacheMinBytes: runtimeConfig?.loading?.shardCache?.rangeCacheMinBytes,
      verificationBufferBytes: runtimeConfig?.loading?.shardCache?.verificationBufferBytes,
      retainedVerifiedBytes: runtimeConfig?.loading?.shardCache?.retainedVerifiedBytes,
      retainedReadAhead: runtimeConfig?.loading?.shardCache?.retainedReadAhead,
    });
    if (httpContext) {
      log?.('Using HTTP range artifact storage context');
      return httpContext;
    }
  }
  return {
    loadShard: createHttpShardLoader(modelUrl, manifest, log),
  };
}

// ============================================================================
// Pipeline Initialization
// ============================================================================


async function fetchManifestPayload(manifestUrl) {
  const response = await fetch(manifestUrl);
  if (!response.ok) {
    throw new Error(`Failed to fetch manifest: ${response.status}`);
  }
  const text = await response.text();
  return {
    text,
    manifest: parseManifest(text),
  };
}


export async function initializeInference(modelUrl, options = {}) {
  const log = options.log || (( msg) => debugLog.info('TestHarness', msg));
  const onProgress = options.onProgress || (() => {});
  if (options.runtime?.runtimeConfig) {
    setRuntimeConfig(options.runtime.runtimeConfig);
  }

  const hotSwapConfig = getRuntimeConfig().shared.hotSwap;
  const intentBundleConfig = getRuntimeConfig().shared.intentBundle;
  if (hotSwapConfig.enabled && hotSwapConfig.manifestUrl) {
    const [
      hotSwapManifestModule,
      hotSwapRuntimeModule,
    ] = await Promise.all([
      loadHotSwapManifestModule(),
      loadHotSwapRuntimeModule(),
    ]);
    const rolloutDecision = hotSwapRuntimeModule.evaluateHotSwapRollout(hotSwapConfig, {
      modelUrl,
      subjectId: options.modelId || null,
      sessionId: options.sessionId || null,
      optInTag: options.hotSwapOptInTag || null,
    });
    if (!rolloutDecision.allowed) {
      log(`Hot-swap: rollout skipped (${rolloutDecision.reason})`);
    } else {
      onProgress('hotswap', 0.05, 'Loading hot-swap manifest...');
      log(`Hot-swap: loading manifest ${hotSwapConfig.manifestUrl}`);
      const hotSwapManifest = await hotSwapManifestModule.fetchHotSwapManifest(hotSwapConfig.manifestUrl);
      const verification = await hotSwapManifestModule.verifyHotSwapManifest(hotSwapManifest, hotSwapConfig, {
        source: {
          kind: 'remote',
          isLocal: false,
          url: hotSwapConfig.manifestUrl,
        },
      });
      if (!verification.ok) {
        throw new Error(`Hot-swap manifest rejected: ${verification.reason}`);
      }
      log(
        `Hot-swap manifest accepted: ${hotSwapManifest.bundleId} (${verification.reason}, rollout=${rolloutDecision.reason})`
      );
    }
  }

  // 1. Initialize WebGPU
  onProgress('init', 0, 'Initializing WebGPU...');
  log('Initializing WebGPU...');

  await withInitializationPhase(
    'initDevice',
    { modelUrl },
    () => initDevice()
  );
  const device = getDevice();
  const capabilities = getKernelCapabilities();

  log(`GPU: hasF16=${capabilities.hasF16}, hasSubgroups=${capabilities.hasSubgroups}`);

  // 2. Fetch manifest
  onProgress('manifest', 0.1, 'Fetching manifest...');
  log('Fetching manifest...');

  const manifestUrl = `${modelUrl}/manifest.json`;
  const manifestPayload = await withInitializationPhase(
    'fetchManifest',
    { modelUrl, manifestUrl },
    () => fetchManifestPayload(manifestUrl)
  );
  const artifactSource = await withInitializationPhase(
    'resolveArtifactSource',
    { modelUrl, manifestUrl },
    () => resolveManifestArtifactSource({
      modelId: options.modelId || manifestPayload.manifest?.modelId || modelUrl,
      baseUrl: modelUrl,
      manifest: null,
      trace: [],
    }, manifestPayload)
  );
  const manifest = artifactSource.manifest;
  const manifestHash = await sha256ManifestText(manifestPayload.text);
  const storageManifest = artifactSource.storageManifest ?? manifest;
  const storageModelUrl = artifactSource.storageBaseUrl ?? modelUrl;

  if (intentBundleConfig.enabled && intentBundleConfig.bundleUrl) {
    const intentBundleModule = await loadIntentBundleModule();
    onProgress('intent', 0.12, 'Loading intent bundle...');
    log(`Intent bundle: loading ${intentBundleConfig.bundleUrl}`);
    const bundle = await intentBundleModule.fetchIntentBundle(intentBundleConfig.bundleUrl);
    const kernelRegistryVersion = intentBundleConfig.requireKernelRegistryVersion
      ? await intentBundleModule.getKernelRegistryVersion()
      : null;
    const verification = await intentBundleModule.verifyIntentBundle(bundle, {
      manifest: intentBundleConfig.requireBaseModelHash ? manifest : null,
      kernelRegistryVersion,
      enforceDeterministicOutput: intentBundleConfig.enforceDeterministicOutput,
    });
    if (!verification.ok) {
      const reason = verification.reasons?.length
        ? `${verification.reason}: ${verification.reasons.join('; ')}`
        : verification.reason;
      throw new Error(`Intent bundle rejected: ${reason}`);
    }
    log(`Intent bundle accepted (${verification.reason})`);
    intentBundleConfig.bundle = bundle;
  }

  const modelLabel = typeof manifest.architecture === 'string'
    ? manifest.architecture
    : (manifest.modelType || manifest.modelId || 'unknown');
  log(`Model: ${modelLabel}`);

  // 3. Create shard loader
  const storageContext = createHarnessShardStorageContext(storageModelUrl, storageManifest, log, {
    loadMode: options.loadMode ?? null,
  });

  // 4. Build runtime options
  
  const runtime = {
    ...options.runtime,
  };

  // 5. Create pipeline
  onProgress('pipeline', 0.2, 'Creating pipeline...');
  log('Creating pipeline...');

  storageContext?.startReadAhead?.();
  let pipeline;
  try {
    pipeline = await withInitializationPhase(
      'createPipeline',
      { modelUrl, modelId: manifest.modelId ?? null },
      () => createPipeline( ( (manifest)), {
        commandContext: options.commandContext ?? null,
        storage: storageContext,
        gpu: { device },
        runtime,
        baseUrl: storageModelUrl,
        onProgress: ( progress) => {
          const pct = 0.2 + progress.percent * 0.8;
          onProgress(progress.stage || 'loading', pct, progress.message);
        },
      })
    );
  } finally {
    storageContext?.releaseRetainedSources?.();
    finalizePipelineStorageTelemetry(pipeline?.stats?.pipelineLoadTiming, storageContext);
  }

  onProgress('complete', 1, 'Ready');
  log('Pipeline ready');

  // Snapshot active configuration for diffing
  const configSnapshot = {
     kernelPathId: pipeline.resolvedKernelPath?.id || null,
     kernelPathName: pipeline.resolvedKernelPath?.name || null,
     // Detailed per-op view could be expanded here if needed
  };

  return { pipeline, manifest, manifestHash, capabilities, configSnapshot };
}

// ============================================================================
// Test State (for browser automation)
// ============================================================================


export function createTestState() {
  return {
    ready: false,
    loading: false,
    loaded: false,
    generating: false,
    done: false,
    output: '',
    tokens: [],
    errors: [],
    model: null,
  };
}
