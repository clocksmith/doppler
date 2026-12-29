import assert from 'node:assert/strict';
import { load } from '../../src/loader/model-load.js';
import { resolveRuntimeConfig } from '../../src/config/runtime.js';
import { createLayerPartitionPlan } from '../../src/config/layer-partition-plan.js';
import { createRDRRManifestFixture } from '../helpers/rdrr-manifest-fixture.js';
import { setDevice } from '../../src/gpu/device.js';

// Exercise the production coordinator through materialization ports, without GPU claims.
function fixture({
  mode = 'eager-resident',
  interleaveWithLayers = false,
  format = 'qwen3_5',
  materialize,
  onLayer,
  onFinalWeights,
  dense = false,
} = {}) {
  const manifest = createRDRRManifestFixture();
  manifest.architecture.numLayers = 4;
  if (!dense) manifest.moeConfig = { numExperts: 8, numExpertsPerToken: 2,
    expertFormat: format, expertIntermediateSize: 8, sharedExpertIntermediateSize: 8 };
  const calls = [], progress = [], banks = new Map();
  const loader = {
    manifest, heapManager: {}, modelId: null, isLoaded: false, isUnifiedMemory: true,
    tensorLocations: new Map(), layers: new Map(), experts: new Map(), gpuBuffers: new Set(),
    _memoryMonitor: null,
    _loadingConfig: resolveRuntimeConfig({ loading: { expertPreparation: { mode, interleaveWithLayers } } }).loading,
    shardCache: { size: 0, totalBytes: 0, hasCustomLoader: true,
      customReadStats: { bytesRead: 0, shardsRead: 0 },
      configureForModel() {}, resetCustomReadStats() {}, clear() {} },
    _startMemoryLogging() { this._memoryMonitor = {}; },
    _stopMemoryLogging() { this._memoryMonitor = null; },
    _assertResidentBudget(stage) { calls.push(`budget:${stage}`); },
    async _buildTensorLocations() {},
    async _loadShard() { throw new Error('Unexpected shard request'); },
    async _loadEmbeddings() { calls.push('embeddings'); },
    async _loadFinalWeights() { calls.push('head'); await onFinalWeights?.(); },
    _prefetchLayerShards() {},
    async _loadLayer(layer) { calls.push(`layer:${layer}`); await onLayer?.(layer); this.layers.set(layer, {}); },
    async loadExpert(layer, expert) {
      calls.push(`expert:${layer}:${expert}`);
      assert.equal(this.isLoaded, false, 'No ready flag while an expert bank is still loading');
      await materialize?.(layer);
      const bank = { numExperts: 8, expertFormat: format };
      banks.set(layer, bank);
      this.experts.set(`bank:${layer}`, bank);
      return bank;
    },
    async unload() {
      calls.push('unload'); this.isLoaded = false; this.modelId = null;
      this.layers.clear(); this.experts.clear(); banks.clear();
      this.manifest = null; this.loadTiming = null;
    },
  };
  const execute = options => load.call(loader, manifest.modelId, { verifyHashes: true,
    onProgress: event => progress.push(event), ...options });
  return { loader, manifest, calls, progress, banks, execute };
}

function deferred() {
  let resolve;
  const promise = new Promise(done => { resolve = done; });
  return { promise, resolve };
}

{
  const config = resolveRuntimeConfig({ loading: { expertPreparation: { mode: 'eager-resident' } } });
  assert.equal(config.loading.expertPreparation.mode, 'eager-resident');
  assert.equal(resolveRuntimeConfig().loading.expertPreparation.mode, 'on-demand');
  for (const expertPreparation of [null, 'eager-resident', { mode: 'eager' }, { mode: null }]) {
    assert.throws(() => resolveRuntimeConfig({ loading: { expertPreparation } }), /expertPreparation.mode/);
  }
}

for (const mode of ['on-demand', 'eager-resident']) {
  const f = fixture({ mode });
  await f.execute();
  assert.equal(f.loader.isLoaded, true);
  const receipt = f.loader.loadTiming.expertPreparation;
  assert.equal(receipt.mode, mode);
  assert.equal(receipt.status, mode === 'on-demand' ? 'deferred' : 'complete');
  assert.equal(receipt.layerCount, 4);
  assert.equal(receipt.preparedBanks, mode === 'on-demand' ? 0 : 4);
  assert.deepEqual(f.calls.filter(call => call.startsWith('expert:')),
    mode === 'on-demand' ? [] : [0, 1, 2, 3].map(layer => `expert:${layer}:0`));
  assert.equal(f.progress.at(-1).stage, 'complete');
  if (mode === 'eager-resident') {
    assert(f.calls.indexOf('head') < f.calls.indexOf('expert:0:0'));
    assert.equal(f.progress.filter(event => event.stage === 'experts').length, 4);
    assert(f.loader.loadTiming.phasesMs.expertPreparation >= 0);
  }
}

{
  const f = fixture({ dense: true });
  await f.execute();
  assert.equal(f.loader.loadTiming.expertPreparation, null, 'Dense models have no expert preparation');
  assert.equal(f.banks.size, 0);
}

{
  const f = fixture({ format: 'gemma4' });
  await f.execute();
  assert.equal(f.loader.loadTiming.expertPreparation.preparedBanks, 4);
}

{
  const f = fixture();
  const plan = createLayerPartitionPlan({ modelId: f.manifest.modelId,
    numLayers: 4, hiddenSize: 4, vocabSize: 8, splitLayer: 2 });
  await f.execute({ partition: { plan, index: 1 } });
  assert.deepEqual([...f.banks.keys()], [2, 3], 'Preparation respects assigned layer indices');
}

for (const format of ['mixtral', 'gpt-oss', 'unknown']) {
  const f = fixture({ format });
  await assert.rejects(f.execute(), /unsupported for expertFormat/);
  assert.equal(f.loader.layers.size, 0, 'Reject unsupported eager residency before base-weight allocation');
  assert(!f.calls.some(call => call.startsWith('expert:')));
}

{
  const f = fixture();
  delete f.loader._loadingConfig.expertPreparation;
  await assert.rejects(f.execute(), /expertPreparation.mode/, 'Direct callers must supply resolved policy');
}

{
  const entered = deferred(), resume = deferred();
  const f = fixture({ async materialize(layer) {
    if (layer === 1) { entered.resolve(); await resume.promise; }
  } });
  const loading = f.execute();
  await entered.promise;
  assert.equal(f.loader.isLoaded, false);
  assert.equal(f.loader.loadTiming.expertPreparation.status, 'running');
  assert(!f.progress.some(event => event.stage === 'complete'));
  resume.resolve(); await loading;
  assert.equal(f.loader.isLoaded, true);
}

{
  const entered = deferred(), resume = deferred(), controller = new AbortController();
  const reason = new Error('Stop expert preparation');
  const f = fixture({ async materialize(layer) {
    if (layer === 1) { entered.resolve(); await resume.promise; }
  } });
  const loading = f.execute({ signal: controller.signal }).catch(error => error);
  await entered.promise;
  controller.abort(reason);
  await Promise.resolve();
  assert(!f.calls.includes('unload'), 'Cancellation cannot clean up an in-flight materialization');
  resume.resolve();
  assert.equal(await loading, reason);
  assert(f.calls.includes('unload'));
  assert(!f.calls.includes('expert:2:0'));
  assert.equal(f.loader.isLoaded, false);
  assert.equal(f.loader.experts.size, 0);
  assert.equal(f.loader._memoryMonitor, null);
  assert.equal(f.loader.loadTiming.status, 'failed');
  assert.equal(f.loader.loadTiming.expertPreparation.status, 'cancelled');
  assert.equal(f.loader.manifest, f.manifest, 'Custom source remains available for an explicit retry');
  assert(!f.progress.some(event => event.stage === 'complete'));
  await f.execute();
  assert.equal(f.loader.isLoaded, true, 'A settled cancelled load can be retried');
}

{
  const reason = new Error('Expert upload failed');
  const f = fixture({ async materialize(layer) { if (layer === 1) throw reason; } });
  await assert.rejects(f.execute(), error => error === reason);
  assert.equal(f.loader.loadTiming.expertPreparation.status, 'failed');
  assert.equal(f.loader.loadTiming.failedPhase, 'expertPreparation');
  assert(f.loader.loadTiming.phasesMs.expertPreparation >= 0);
  assert.equal(f.loader.isLoaded, false);
  assert.equal(f.banks.size, 0);
}

{
  const queued = deferred(), settled = deferred(), controller = new AbortController();
  setDevice({ features: new Set(), limits: {}, createBindGroup() {}, lost: new Promise(() => {}),
    queue: { submit() {}, onSubmittedWorkDone() { queued.resolve(); return settled.promise; } } }, { platformConfig: null });
  try {
    const f = fixture();
    const loading = f.execute({ signal: controller.signal }).catch(error => error);
    await queued.promise;
    assert.equal(f.banks.size, 4);
    assert.equal(f.loader.isLoaded, false, 'Uploads must settle before readiness');
    controller.abort();
    await Promise.resolve();
    assert(!f.calls.includes('unload'), 'Queued uploads retain ownership after cancellation');
    settled.resolve();
    assert.equal((await loading).name, 'AbortError');
    assert(f.calls.includes('unload'));
    assert.equal(f.loader.loadTiming.expertPreparation.status, 'cancelled');
  } finally { setDevice(null, { platformConfig: null }); }
}

{
  const controller = new AbortController(); controller.abort();
  const f = fixture();
  await assert.rejects(f.execute({ signal: controller.signal }), { name: 'AbortError' });
  assert.deepEqual(f.calls, [], 'Pre-aborted opening must not destroy an existing owner');
}

for (const [mode, format] of [['eager-resident', 'qwen3_5'], ['on-demand', 'mixtral']]) {
  const f = fixture({ mode, format });
  f.loader._loadingConfig.expertCache.qwen35Pager.enabled = true;
  await assert.rejects(f.execute(), /Qwen bank paging requires qwen3_5 experts and on-demand/);
  assert(!f.calls.includes('embeddings'), 'invalid paging policy rejects before weight allocation');
}
{
  const f = fixture({ mode: 'on-demand' });
  f.loader._loadingConfig.expertCache.qwen35Pager.enabled = true;
  await f.execute();
  assert.equal(f.loader.isLoaded, true);
  assert(!f.calls.some(call => call.startsWith('expert:')), 'paging does not eagerly allocate expert banks');
}

// Interleaved schema validation
{
  assert.equal(resolveRuntimeConfig().loading.expertPreparation.interleaveWithLayers, false);
  const cfg = resolveRuntimeConfig({ loading: { expertPreparation: { mode: 'eager-resident', interleaveWithLayers: true } } });
  assert.equal(cfg.loading.expertPreparation.mode, 'eager-resident');
  assert.equal(cfg.loading.expertPreparation.interleaveWithLayers, true);
  for (const bad of [
    { mode: 'eager-resident', interleaveWithLayers: 'yes' },
    { mode: 'eager-resident', interleaveWithLayers: null },
    { mode: 'eager-resident', interleaveWithLayers: 1 },
  ]) {
    assert.throws(() => resolveRuntimeConfig({ loading: { expertPreparation: bad } }), /interleaveWithLayers must be a boolean/);
  }
  assert.throws(
    () => resolveRuntimeConfig({ loading: { expertPreparation: { mode: 'on-demand', interleaveWithLayers: true } } }),
    /interleaveWithLayers requires mode="eager-resident"/
  );
}

// Interleaved ordering, timing separation, and deferred readiness until settlement
{
  const queued = deferred(), settled = deferred();
  setDevice({ features: new Set(), limits: {}, createBindGroup() {}, lost: new Promise(() => {}),
    queue: { submit() {}, onSubmittedWorkDone() { queued.resolve(); return settled.promise; } } }, { platformConfig: null });
  try {
    const f = fixture({ mode: 'eager-resident', interleaveWithLayers: true });
    const loading = f.execute();
    await queued.promise;
    assert.equal(f.loader.isLoaded, false, 'Interleaved load must not report ready before queue settlement');
    assert.equal(f.loader.loadTiming.expertPreparation.status, 'running');
    assert.equal(f.loader.loadTiming.expertPreparation.preparedBanks, 4);
    settled.resolve();
    await loading;
    assert.equal(f.loader.isLoaded, true);
    const receipt = f.loader.loadTiming.expertPreparation;
    assert.equal(receipt.mode, 'eager-resident');
    assert.equal(receipt.status, 'complete');
    assert.equal(receipt.layerCount, 4);
    assert.equal(receipt.preparedBanks, 4);
    const ordered = f.calls.filter(c => c.startsWith('layer:') || c.startsWith('expert:') || c === 'head');
    assert.deepEqual(ordered, [
      'layer:0', 'expert:0:0',
      'layer:1', 'expert:1:0',
      'layer:2', 'expert:2:0',
      'layer:3', 'expert:3:0',
      'head',
    ]);
    assert(f.loader.loadTiming.phasesMs.layers >= 0);
    assert(f.loader.loadTiming.phasesMs.expertPreparation >= 0);
    const expertEvents = f.progress.filter(e => e.stage === 'experts');
    assert.equal(expertEvents.length, 4);
    for (const e of expertEvents) {
      assert(e.progress >= 0.80 && e.progress <= 0.85, `Interleaved expert progress out of layer band: ${e.progress}`);
    }
    const progressValues = f.progress.map(e => e.progress).filter(v => typeof v === 'number');
    for (let i = 1; i < progressValues.length; i++) {
      assert(progressValues[i] >= progressValues[i - 1],
        `Progress must be monotonically non-decreasing: ${progressValues[i - 1]} -> ${progressValues[i]}`);
    }
  } finally { setDevice(null, { platformConfig: null }); }
}

// Partitioned interleaved load respects layerRange
{
  const f = fixture({ mode: 'eager-resident', interleaveWithLayers: true });
  const plan = createLayerPartitionPlan({ modelId: f.manifest.modelId,
    numLayers: 4, hiddenSize: 4, vocabSize: 8, splitLayer: 2 });
  await f.execute({ partition: { plan, index: 1 } });
  assert.deepEqual([...f.banks.keys()], [2, 3]);
  assert.equal(f.loader.loadTiming.expertPreparation.layerCount, 2);
  assert.equal(f.loader.loadTiming.expertPreparation.preparedBanks, 2);
  const ordered = f.calls.filter(c => c.startsWith('layer:') || c.startsWith('expert:') || c === 'head');
  assert.deepEqual(ordered, ['layer:2', 'expert:2:0', 'layer:3', 'expert:3:0', 'head']);
}

// Interleaved error during loadExpert settles queue before unload and sets failedPhase='expertPreparation'
{
  const reason = new Error('Interleaved expert upload failed');
  const queued = deferred(), settled = deferred();
  setDevice({ features: new Set(), limits: {}, createBindGroup() {}, lost: new Promise(() => {}),
    queue: { submit() {}, onSubmittedWorkDone() { queued.resolve(); return settled.promise; } } }, { platformConfig: null });
  try {
    const f = fixture({ mode: 'eager-resident', interleaveWithLayers: true,
      async materialize(layer) { if (layer === 1) throw reason; } });
    const loading = f.execute().catch(error => error);
    await queued.promise;
    await Promise.resolve();
    assert(!f.calls.includes('unload'), 'Submitted expert uploads must settle before unload on loadExpert error');
    settled.resolve();
    assert.equal(await loading, reason);
    assert(f.calls.includes('unload'));
    assert.equal(f.loader.loadTiming.expertPreparation.status, 'failed');
    assert.equal(f.loader.loadTiming.failedPhase, 'expertPreparation');
    assert(f.loader.loadTiming.phasesMs.expertPreparation >= 0);
    assert.equal(f.loader.isLoaded, false);
  } finally { setDevice(null, { platformConfig: null }); }
}

// Interleaved abort during subsequent _loadLayer settles queue before unload and marks receipt cancelled
{
  const entered = deferred(), resume = deferred(), queued = deferred(), settled = deferred();
  const controller = new AbortController();
  const reason = new Error('Abort during layer 2');
  setDevice({ features: new Set(), limits: {}, createBindGroup() {}, lost: new Promise(() => {}),
    queue: { submit() {}, onSubmittedWorkDone() { queued.resolve(); return settled.promise; } } }, { platformConfig: null });
  try {
    const f = fixture({ mode: 'eager-resident', interleaveWithLayers: true,
      async onLayer(layer) { if (layer === 2) { entered.resolve(); await resume.promise; } } });
    const loading = f.execute({ signal: controller.signal }).catch(error => error);
    await entered.promise;
    assert.equal(f.banks.size, 2);
    controller.abort(reason);
    resume.resolve();
    await queued.promise;
    await Promise.resolve();
    assert(!f.calls.includes('unload'), 'Interleaved abort during _loadLayer must settle queue before unload');
    settled.resolve();
    assert.equal(await loading, reason);
    assert(f.calls.includes('unload'));
    assert(!f.calls.includes('expert:2:0'));
    assert.equal(f.loader.loadTiming.expertPreparation.status, 'cancelled');
    assert.equal(f.loader.loadTiming.failedPhase, 'layers');
  } finally { setDevice(null, { platformConfig: null }); }
}

// Interleaved error during _loadFinalWeights settles queue before unload and marks receipt failed
{
  const reason = new Error('Final weights failed after interleaved experts');
  const queued = deferred(), settled = deferred();
  setDevice({ features: new Set(), limits: {}, createBindGroup() {}, lost: new Promise(() => {}),
    queue: { submit() {}, onSubmittedWorkDone() { queued.resolve(); return settled.promise; } } }, { platformConfig: null });
  try {
    const f = fixture({ mode: 'eager-resident', interleaveWithLayers: true,
      async onFinalWeights() { throw reason; } });
    const loading = f.execute().catch(error => error);
    await queued.promise;
    await Promise.resolve();
    assert(!f.calls.includes('unload'), 'Interleaved error during _loadFinalWeights must settle queue before unload');
    settled.resolve();
    assert.equal(await loading, reason);
    assert(f.calls.includes('unload'));
    assert.equal(f.loader.loadTiming.expertPreparation.status, 'failed');
    assert.equal(f.loader.loadTiming.failedPhase, 'finalWeights');
    assert.equal(f.loader.isLoaded, false);
  } finally { setDevice(null, { platformConfig: null }); }
}

// Falsy abort reason (AbortController.abort(null)) during interleaved expert, later layer, final weights, and final queue settlement
// must reject with exact null, settle queued uploads before unload, and leave zero resident banks.
for (const phase of ['expert', 'layer', 'finalWeights', 'settlement']) {
  const entered = deferred(), resume = deferred(), queued = deferred(), settled = deferred();
  const controller = new AbortController();
  let settlementCalls = 0;
  setDevice({ features: new Set(), limits: {}, createBindGroup() {}, lost: new Promise(() => {}),
    queue: { submit() {}, onSubmittedWorkDone() { settlementCalls++; queued.resolve(); return settled.promise; } } },
    { platformConfig: null });
  try {
    const f = fixture({
      mode: 'eager-resident',
      interleaveWithLayers: true,
      async materialize(layer) {
        if (phase === 'expert' && layer === 1) { entered.resolve(); await resume.promise; }
      },
      async onLayer(layer) {
        if (phase === 'layer' && layer === 2) { entered.resolve(); await resume.promise; }
      },
      async onFinalWeights() {
        if (phase === 'finalWeights') { entered.resolve(); await resume.promise; }
      },
    });
    let rejected = false;
    let caught = Symbol('not-caught');
    const loading = f.execute({ signal: controller.signal }).then(
      () => {},
      error => { rejected = true; caught = error; }
    );
    if (phase === 'settlement') {
      await queued.promise;
      controller.abort(null);
      await Promise.resolve();
      assert(!f.calls.includes('unload'), `abort(null) during ${phase} must wait for settlement before unload`);
      settled.resolve();
    } else {
      await entered.promise;
      controller.abort(null);
      resume.resolve();
      await queued.promise;
      await Promise.resolve();
      assert(!f.calls.includes('unload'), `abort(null) during ${phase} must settle queue before unload`);
      settled.resolve();
    }
    await loading;
    assert.equal(rejected, true, `abort(null) during ${phase} must reject load()`);
    assert.equal(caught, null, `abort(null) during ${phase} must preserve exact falsy reason`);
    assert.equal(settlementCalls, 1, `abort(null) during ${phase} must settle queue once`);
    assert(f.calls.includes('unload'), `abort(null) during ${phase} must unload`);
    assert.equal(f.banks.size, 0, `abort(null) during ${phase} must not leak resident banks`);
    assert.equal(f.loader.experts.size, 0);
    assert.equal(f.loader.isLoaded, false);
    assert.equal(f.loader.loadTiming.status, 'failed');
    assert.equal(f.loader.loadTiming.expertPreparation.status, 'cancelled');
  } finally { setDevice(null, { platformConfig: null }); }
}

console.log('expert-preparation.test: preparation, deferred readiness, cancellation, cleanup and retry passed');
