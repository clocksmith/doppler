export { createRuleRegistry } from '../../rules/rule-registry.js';
import { enterDiagnosticObserver, resolveDiagnosticObserver } from '../../debug/log.js';
import { resolveExecutionRegistries } from '../../config/execution-registry-contract.js';
import { getDefaultRuleRegistry, enterRuleRegistry, isRuleRegistry, DEFAULT_RULE_REGISTRY } from '../../rules/rule-registry.js';
import { getDefaultKernelRegistry, enterKernelRegistry, DEFAULT_KERNEL_REGISTRY } from '../../gpu/kernels/kernel-configs.js';
import { isKernelRegistry } from '../../config/kernel-registry-contract.js';
import {
  runWithShaderSourceScope,
  streamWithShaderSourceScope,
  getStorageShaderSourceScope,
} from '../../gpu/kernels/shader-source-scope.js';
import { applyPipelineContexts } from './context.js';
import { isDeviceLost } from '../../memory/device-residency.js';

export function resolvePipelineRegistries({ ruleRegistry = getDefaultRuleRegistry(), kernelRegistry = getDefaultKernelRegistry() } = {}) {
  if (!isRuleRegistry(ruleRegistry)) throw new Error('Pipeline requires a constructed rule registry.');
  const resolved = resolveExecutionRegistries({ ruleRegistry, kernelRegistry });
  return Object.freeze({ ...resolved, isCanonical: ruleRegistry.identity === DEFAULT_RULE_REGISTRY.identity
    && kernelRegistry.identity === DEFAULT_KERNEL_REGISTRY.identity });
}

const owners = new WeakMap();
// Method syntax is not an ownership contract: forwarding/wrapped functions may
// return promises or iterators. Families declare differences explicitly.
export const PIPELINE_OPERATIONS = Object.freeze({
  initialize: 'execution', loadModel: 'execution',
  transcribeImage: 'execution', transcribeVideo: 'execution', transcribeAudio: 'execution',
  generate: 'streaming', generateTokens: 'streaming', generateWithPrefixKV: 'streaming',
  generateTokenIds: 'execution', decodeStepLogits: 'execution',
  prefillWithToken: 'execution', decodeStepWithToken: 'execution',
  advanceWithToken: 'execution', advanceWithTokenAndEmbedding: 'execution',
  prefillKVOnly: 'execution', prefillForLoRATraining: 'execution',
  computeDiffusionGemmaCanvasLogits: 'execution', computeDiffusionGemmaCanvasStep: 'execution',
  projectHiddenStates: 'execution',
  prefillWithEmbedding: 'execution', prefillWithLogits: 'execution',
  prefillWithTokenLogits: 'execution', prefillWithTokenLogitsFromKV: 'execution',
  prefillWithTargetTokenLogProbs: 'execution',
  embed: 'execution', embedBatch: Object.freeze({ kind: 'execution', context: 'explicit' }), planEmbeddingPacks: 'execution', embedPack: 'execution', encodeSequence: 'execution',
  embedImage: 'execution', embedAudio: 'execution',
  setLoRAAdapter: 'mutation', setPreloadedWeights: 'mutation', applyKVCacheSnapshot: 'mutation',
  beginDiagnosticSequence: 'mutation', endDiagnosticSequence: 'mutation',
  replayChannelRotation: 'execution',
  beginChannelGainRequest: 'mutation', beginChannelRotationRequest: 'mutation',
  createGenerationContext: 'mutation',
  reset: 'reset', resetForBatch: 'reset', resetGenerationState: 'reset', resetToSeqLen: 'reset',
  releaseGPUResources: 'mutation', unload: 'shutdown',
  getStats: 'inspection', getExpertLoadingStats: 'inspection', getBatchingStats: 'inspection', getMemoryStats: 'inspection',
  getKVCacheStats: 'inspection', getBufferPool: 'inspection', getActiveLoRA: 'inspection',
  getKernelCapabilities: 'inspection',
  inferJSON: 'execution', infer: 'execution', scoreRows: 'execution',
  assertReady: 'inspection', resolveCoreOptions: 'inspection',
  getPrefillSchedulingPolicy: 'inspection',
  setPrefillSchedulingPolicy: 'live-setting', resetPrefillSchedulingPolicy: 'live-setting',
  resetCoreEncoder: 'execution', appendCoreEncoderTokens: 'execution', prefillCore: 'execution',
});
const operationKinds = new Set(['execution', 'streaming', 'mutation', 'live-setting', 'reset', 'inspection', 'shutdown']);

function assertOpen(owner) {
  if (owner.closing) throw new Error('Pipeline is closing or closed; reload the model before starting work.');
  if (owner.pipeline.isLoaded === false) throw new Error('Pipeline is unloaded; load the model before starting work.');
}

function assertMutable(owner) {
  assertOpen(owner);
  if (owner.pending || owner.mutating || owner.pipeline.isGenerating) {
    throw new Error('Pipeline operation is in progress; finish active work before changing session state.');
  }
}

function beginOperation(owner) {
  assertOpen(owner);
  if (owner.mutating) throw new Error('Pipeline adapter change is in progress; finish it before starting work.');
  if (owner.streams.size > 0) {
    throw new Error('Pipeline stream is in progress; finish or close the active stream before starting another operation on this pipeline.');
  }
  owner.pending += 1;
  return () => { owner.pending -= 1; notifyIdle(owner); };
}

function notifyIdle(owner) {
  if (!owner.pending && !owner.mutating) owner.onIdle?.();
}

export async function runPipelineOperation(pipeline, action, signal) {
  const owner = owners.get(scopePipelineShaders(pipeline));
  // Internal calls use the original pipeline, as scoped methods do, without
  // acquiring their own lease again. External handles retain the guarded view.
  return runOperation(owner, 'execute', () => action(owner.pipeline), false, signal);
}

async function runOperation(owner, key, action, explicit = false, signal) {
  const release = beginOperation(owner);
  try {
    signal?.throwIfAborted();
    if (explicit) return await action();
    return await runWithShaderSourceScope(owner.scope, () => invoke(owner, key, () => {
      assertOpen(owner);
      return action();
    }), signal);
  } finally { release(); }
}

function streamOperation(owner, key, action, signal) {
  let iterator, ended = false, cleanupObserved = false;
  function start() {
    if (!iterator) {
      const release = beginOperation(owner);
      try {
        iterator = streamWithShaderSourceScope(owner.scope, () => stream(owner, key, () => {
          assertOpen(owner);
          return action();
        }), signal);
      } catch (error) {
        release();
        throw error;
      }
      owner.streams.add(iterator);
      iterator.closed.catch(error => {
        if (!cleanupObserved) owner.cleanupFailures.add(error);
      }).finally(() => {
        owner.streams.delete(iterator);
        release();
      });
    }
    return iterator;
  }
  return {
    [Symbol.asyncIterator]() { return this; },
    async next(value) { return ended ? { done: true, value: undefined } : start().next(value); },
    async return(value) {
      if (ended || !iterator) { ended = true; return { done: true, value }; }
      ended = true;
      try { return await iterator.return(value); }
      catch (error) { cleanupObserved = true; owner.cleanupFailures.delete(error); throw error; }
    },
    async throw(error) { ended = true; if (iterator) return iterator.throw(error); throw error; },
  };
}

function closeOwner(owner, action) {
  if (!owner.closeTask) {
    owner.closing = true;
    const idle = owner.pending || owner.mutating
      ? new Promise(resolve => { owner.onIdle = resolve; }) : Promise.resolve();
    for (const iterator of owner.streams) iterator.return().catch(() => {});
    owner.closeTask = idle.then(async () => {
      const errors = [...owner.cleanupFailures];
      try { await runWithShaderSourceScope(owner.scope, () => invoke(owner, 'unload', action)); }
      catch (error) { errors.push(error); }
      if (errors.length === 1) throw errors[0];
      if (errors.length > 1) throw new AggregateError(errors, 'Pipeline cleanup failed.');
    });
  }
  return owner.closeTask;
}

export function updatePipelineAdapter(pipeline, prepare) {
  return mutatePipelineAdapter(pipeline, prepare, true);
}

export function preparePipelineAdapter(pipeline, prepare) {
  return mutatePipelineAdapter(pipeline, prepare, false);
}

async function mutatePipelineAdapter(pipeline, prepare, activate) {
  const scoped = scopePipelineShaders(pipeline);
  const owner = owners.get(scoped);
  assertMutable(owner);
  owner.mutating = true;
  try {
    return await runWithShaderSourceScope(owner.scope, () => invoke(owner, 'setLoRAAdapter', async () => {
      assertOpen(owner);
      const adapter = await prepare();
      assertOpen(owner);
      assertDeviceAvailable(owner.pipeline, 'setLoRAAdapter');
      if (activate) owner.pipeline.setLoRAAdapter(adapter);
      return adapter;
    }));
  } finally { owner.mutating = false; notifyIdle(owner); }
}

function assertDeviceAvailable(pipeline, operation) {
  const lost = isDeviceLost(pipeline.gpuContext?.device);
  if (lost && operation !== 'unload' && operation !== 'cleanup') {
    throw new Error('Pipeline device is lost; reload this model on a live device.');
  }
  return lost;
}

function enterCompatibilityContext(owner, operation) {
  const pipeline = owner.pipeline;
  const lost = assertDeviceAvailable(pipeline, operation);
  const restoreObserver = enterDiagnosticObserver(owner.observer);
  const restoreRules = enterRuleRegistry(owner.ruleRegistry);
  const restoreKernels = enterKernelRegistry(owner.kernelRegistry);
  let restoreContext;
  const restore = () => {
    const errors = [];
    for (const step of [restoreContext, restoreKernels, restoreRules, restoreObserver]) {
      if (typeof step !== 'function') continue;
      try { step(); } catch (error) { errors.push(error); }
    }
    if (errors.length === 1) throw errors[0];
    if (errors.length > 1) {
      throw new AggregateError(errors, 'Compatibility context cleanup failed.', { cause: errors[0] });
    }
  };
  try {
    restoreContext = applyPipelineContexts({}, {
      runtimeConfig: pipeline.runtimeConfig,
      gpu: lost ? null : pipeline.gpuContext,
    }).restore;
    return restore;
  } catch (error) {
    try { restore(); } catch { /* preserve context setup error */ }
    throw error;
  }
}

async function invoke(owner, operation, action) {
  const restore = enterCompatibilityContext(owner, operation);
  try { return await action(); } finally { restore(); }
}

async function* stream(owner, operation, action) {
  const restore = enterCompatibilityContext(owner, operation);
  try { yield* action(); } finally { restore(); }
}

export function scopePipelineShaders(pipeline, scope, operations = pipeline.operationContract, registries, observer) {
  const existing = owners.get(pipeline);
  if (existing) {
    if (scope !== undefined && scope !== existing.scope) throw new Error('Pipeline shader scope is already bound.');
    if (registries && (registries.ruleRegistry !== existing.ruleRegistry || registries.kernelRegistry !== existing.kernelRegistry)) {
      throw new Error('Pipeline registries are already bound.');
    }
    return existing.proxy;
  }
  const ruleRegistry = registries?.ruleRegistry ?? getDefaultRuleRegistry();
  const kernelRegistry = registries?.kernelRegistry ?? getDefaultKernelRegistry();
  if (!isRuleRegistry(ruleRegistry) || !isKernelRegistry(kernelRegistry)) throw new Error('Pipeline requires constructed registry instances.');
  const contract = Object.freeze({ ...PIPELINE_OPERATIONS, ...operations });
  for (const [method, definition] of Object.entries(contract)) {
    const kind = typeof definition === 'string' ? definition : definition?.kind;
    if (!operationKinds.has(kind)) throw new Error(`Invalid pipeline operation contract for ${method}: ${kind}`);
    if (typeof definition !== 'string' && (kind !== 'execution' || definition.context !== 'explicit')) {
      throw new Error(`Invalid explicit pipeline operation contract for ${method}.`);
    }
    if (typeof definition !== 'string') Object.freeze(definition);
  }
  const owner = { pipeline, contract, ruleRegistry, kernelRegistry, observer: resolveDiagnosticObserver(observer), scope: scope === undefined ? getStorageShaderSourceScope(pipeline.storageContext) : scope,
    streams: new Set(), cleanupFailures: new Set(), pending: 0, mutating: false, closing: false, closeTask: null, onIdle: null, proxy: null };
  const methods = new Map();
  const proxy = new Proxy(pipeline, {
    get(target, key) {
      const value = Reflect.get(target, key, target);
      if (typeof value !== 'function' || key === 'constructor') return value;
      if (methods.get(key)?.original === value) return methods.get(key).bound;
      const definition = Object.hasOwn(contract, key) ? contract[key] : null;
      const kind = typeof definition === 'string' ? definition : definition?.kind;
      if (!kind) throw new Error(`Pipeline method ${String(key)} requires an explicit operation contract.`);
      let bound;
      if (kind === 'shutdown') {
        bound = (...args) => closeOwner(owner, () => value.apply(target, args));
      } else if (kind === 'streaming') {
        bound = (...args) => streamOperation(owner, key, () => value.apply(target, args), args.at(-1)?.signal);
      } else if (kind === 'execution') {
        const explicit = definition?.context === 'explicit';
        // Explicit orchestrators call only declared services through the guarded
        // view. Each legacy compute call still acquires compatibility scope.
        bound = (...args) => runOperation(owner, key, () => value.apply(explicit ? proxy : target, args), explicit, args.at(-1)?.signal);
      } else if (kind === 'mutation' || kind === 'reset') {
        bound = (...args) => { assertMutable(owner); return value.apply(target, args); };
      } else if (kind === 'live-setting') {
        // Running work reads the setting at its own next boundary, so it need not finish first.
        bound = (...args) => { assertOpen(owner); return value.apply(target, args); };
      } else {
        bound = value.bind(target);
      }
      methods.set(key, { original: value, bound });
      return bound;
    },
  });
  owner.proxy = proxy;
  owners.set(pipeline, owner);
  owners.set(proxy, owner);
  return proxy;
}
