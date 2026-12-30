import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';

import {
  PREFILL_POLICY_INTERACTIVE,
  PREFILL_POLICY_THROUGHPUT,
  createPrefillPace,
  normalizePrefillSchedulingPolicy,
} from '../../src/inference/pipelines/text/generator/prefill/prefill-scheduling-policy.js';

// 1. Strict policy validation & refusal.
assert.equal(normalizePrefillSchedulingPolicy(null), null);
assert.equal(normalizePrefillSchedulingPolicy(PREFILL_POLICY_THROUGHPUT).id, 'throughput');
assert.equal(normalizePrefillSchedulingPolicy(PREFILL_POLICY_INTERACTIVE).yieldBetweenChunks, 'animation-frame');
assert.throws(
  () => normalizePrefillSchedulingPolicy({ id: 'bad-layers', chunkLayers: 0 }),
  /chunkLayers must be null or a positive safe integer/
);
assert.throws(
  () => normalizePrefillSchedulingPolicy({ id: 'bad-mode', chunkSubmitMode: 'later' }),
  /chunkSubmitMode must be null, "sync", or "async"/
);
assert.throws(
  () => normalizePrefillSchedulingPolicy({ id: 'bad-yield', yieldBetweenChunks: 'never' }),
  /yieldBetweenChunks must be "none", "macrotask", or "animation-frame"/
);
assert.throws(
  () => normalizePrefillSchedulingPolicy({ id: 'extra-field', bogus: true }),
  /unknown policy field "bogus"/
);

// 2. Real prefill + CommandRecorder lifecycle with mid-prefill live policy switch.
const target = new URL('../../src/inference/pipelines/text/generator/prefill/prefill-runtime.js', import.meta.url).href;
const prefillModules = new Set([
  target,
  new URL('./prefill-execution.js', target).href,
  new URL('./prefill-sequence.js', target).href,
  new URL('./prefill-logits.js', target).href,
]);
const recorderUrl = new URL('../../src/gpu/command-recorder.js', import.meta.url).href;
const active = new Set();
const probe = { active, submissions: 0, layerOrder: [], tokenChunks: [] };
globalThis.prefillPolicySwitchProbe = probe;
probe.acquire = () => {
  const buffer = { __dopplerFakeGPUBuffer: true, size: 32, usage: 0 };
  active.add(buffer);
  return buffer;
};
probe.device = {
  createCommandEncoder: () => ({ copyBufferToBuffer() {}, finish: () => ({}) }),
  queue: {
    submit() { probe.submissions += 1; },
    onSubmittedWorkDone: () => Promise.resolve(),
  },
};

const poolModule = `
  const p = globalThis.prefillPolicySwitchProbe;
  export const BufferUsage = { STORAGE: 0x8c };
  export const acquireBuffer = () => p.acquire();
  export const getBufferRequestedSize = buffer => buffer.size;
  export const releaseBuffer = buffer => p.active.delete(buffer);
  export const discardBuffer = releaseBuffer;
  export const isBufferActive = buffer => p.active.has(buffer);
  export const isPersistentBuffer = () => false;
  export const getBufferPool = () => ({ settleDeferredDestruction: async () => {} });
  export const readBuffer = () => { throw Error('unexpected readback'); };
  export const readBufferSlice = readBuffer; export const uploadData = readBuffer;
`;

const modules = {
  '../../../../../gpu/device.js': 'export const getDevice = () => globalThis.prefillPolicySwitchProbe.device; export const setTrackSubmits = () => {};',
  '../../embedding/embed.js': `export const embed = async (ids) => {
    const p = globalThis.prefillPolicySwitchProbe;
    p.tokenChunks.push(ids.length);
    return { buffer: p.acquire(), dtype: 'f32', shape: [ids.length, 4] };
  };`,
  '../../execution/layer.js': `export const processLayer = async (layer, _input, _tokens, _prefill, context) => {
    const p = globalThis.prefillPolicySwitchProbe;
    p.layerOrder.push(layer);
    const temporary = p.acquire();
    if (context.recorder) context.recorder.trackTemporaryBuffer(temporary);
    else p.active.delete(temporary);
    return p.acquire();
  };`,
  '../../logits/index.js': 'export const computeLogits = async () => ({ logitsBuffer: "caller-owned" }); export const recordLogitsGPU = computeLogits; export const extractLastPositionLogits = value => value;',
  '../session/session-context.js': 'export const buildLayerContext = () => ({ useGPU: true }); export const debugCheckBuffer = () => {};',
  '../../logits/logits-config.js': 'export const getLogitsWeights = () => ({}); export const getLogitsConfig = () => ({});',
  '../../per-layer/per-layer-inputs.js': 'export const preparePerLayerInputs = async () => null;',
  './prefill-observation.js': `export const probePrefillEmbedding = async () => {}; export const tracePrefillEmbeddingIds = () => {}; export const logPrefillCacheState = () => {};
    export { snapshotPrefillPhase } from ${JSON.stringify(new URL('./prefill-observation.js', target).href)};`,
};

const hooks = registerHooks({
  resolve(specifier, context, next) {
    let source;
    if ((prefillModules.has(context.parentURL) || context.parentURL === recorderUrl) && specifier.endsWith('/buffer-pool.js')) {
      source = poolModule;
    } else if (prefillModules.has(context.parentURL)) {
      source = modules[specifier];
    }
    if (source) return { url: `data:text/javascript,${encodeURIComponent(source)}`, shortCircuit: true };
    return next(specifier, context);
  },
});

try {
  const { _prefill, _prefillInputIdsToLogits, _prefillToHidden, _commitPrefillHiddenChunk } = await import(target);
  const { resolvePrefillTokenChunkSize } = await import('../../src/inference/pipelines/text/generator/prefill/prefill-policy.js');

  const weightsMap = new Map([['embed', new Float32Array(16)]]);
  const host = {
    _state: {
      modelConfig: { hiddenSize: 4, vocabSize: 16, numLayers: 12 },
      weights: weightsMap,
      convLayerStates: new Map(),
      stats: {},
      currentSeqLen: 0,
      useGPU: true,
      prefillSchedulingPolicy: normalizePrefillSchedulingPolicy({
        id: 'throughput',
        chunkLayers: 4,
        chunkSubmitMode: 'async',
        maxInFlightChunks: 2,
        yieldBetweenChunks: 'none',
      }),
      runtimeConfig: {
        inference: {
          session: {
            prefillChunkLayers: 4,
            prefillChunkSubmitMode: 'async',
            prefillMaxInFlightChunks: 2,
            prefillTokenChunkSize: null,
          },
        },
        shared: { debug: { probes: null } },
      },
    },
    _getEffectiveActivationDtype: () => 'f32',
    _resolvePrefillTokenChunkSize(ids) {
      return resolvePrefillTokenChunkSize(this._state, ids.length);
    },
    _prefill,
    _prefillToHidden,
    _commitPrefillHiddenChunk,
  };

  // Layer-chunk live switch: start with 4-layer async chunks, switch at layer 3 to 1-layer sync + macrotask yield.
  const boundaries = [];
  const res = await _prefill.call(host, [1, 2, 3, 4], {
    _returnGpuLogits: true,
    onPrefillChunkBoundary(event) {
      boundaries.push(event);
      if (event.layer === 3) {
        host._state.prefillSchedulingPolicy = normalizePrefillSchedulingPolicy({
          id: 'interactive',
          chunkLayers: 1,
          chunkSubmitMode: 'sync',
          maxInFlightChunks: 1,
          yieldBetweenChunks: 'macrotask',
        });
      }
    },
  });

  assert.equal(res.logitsBuffer, 'caller-owned');
  assert.equal(host._state.weights, weightsMap, 'Weights map reference stays untouched');
  assert.deepEqual(probe.layerOrder, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], 'All 12 layers executed exactly once in order');
  assert.deepEqual(
    boundaries.map((b) => b.layer),
    [3, 4, 5, 6, 7, 8, 9, 10],
    'Chunk boundaries shrink immediately from 4 layers to 1 layer after live switch at layer 3'
  );
  assert.equal(boundaries[0].policyId, 'throughput');
  assert.equal(boundaries[0].chunkSubmitMode, 'async');
  assert.equal(boundaries[1].policyId, 'interactive');
  assert.equal(boundaries[1].chunkSubmitMode, 'sync');
  assert.equal(host._state.stats.prefillPolicyTransitions.length, 1);
  assert.equal(host._state.stats.prefillPolicyTransitions[0].fromPolicyId, 'throughput');
  assert.equal(host._state.stats.prefillPolicyTransitions[0].toPolicyId, 'interactive');
  assert.equal(active.size, 0, 'All intermediate GPU buffers released cleanly after async->sync switch');

  // With sync, more than 64 tokens and a slow GPU a submission holds fewer layers. The fake GPU takes
  // layerMs per layer on a clock of its own. The list has every submission, the last one too.
  const realNow = performance.now, realSubmit = probe.device.queue.submit;
  const submissions = async (numTokens, layerMs, { session = {}, policy = null, layerTypes, clock = (now) => now } = {}) => {
    const before = host._state.runtimeConfig.inference.session;
    host._state.runtimeConfig.inference.session = { ...before, prefillChunkSubmitMode: 'sync', ...session };
    host._state.prefillSchedulingPolicy = policy && normalizePrefillSchedulingPolicy(policy);
    host._state.modelConfig.layerTypes = layerTypes;
    host._state.currentSeqLen = 0;
    probe.layerOrder = [];
    let now = 1000, done = 0, submitted = 0;
    const layers = [], reported = [];
    performance.now = () => clock(now);
    probe.device.queue.submit = () => {
      layers.push(probe.layerOrder.length - submitted);
      submitted = probe.layerOrder.length;
    };
    probe.device.queue.onSubmittedWorkDone = async () => {
      for (; done < probe.layerOrder.length; done++) now += layerMs(probe.layerOrder[done]);
    };
    try {
      await _prefill.call(host, Array.from({ length: numTokens }, () => 1), {
        _returnGpuLogits: true, onPrefillChunkBoundary: (event) => { reported.push(event.layers); },
      });
    } finally {
      performance.now = realNow;
      probe.device.queue.submit = realSubmit;
      probe.device.queue.onSubmittedWorkDone = () => Promise.resolve();
      host._state.runtimeConfig.inference.session = before;
      delete host._state.modelConfig.layerTypes;
    }
    assert.deepEqual(probe.layerOrder, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    assert.deepEqual(reported, layers.slice(0, -1), 'The callback reports every submission but the last');
    assert.equal(active.size, 0, 'No leaked buffers');
    return layers.join();
  };
  const ones = '1,1,1,1,1,1,1,1,1,1,1,1';
  assert.equal(await submissions(65, () => 10), '1,4,4,3', 'A fast GPU: one layer to measure, then the configured four');
  assert.equal(await submissions(65, () => 200), '1,2,2,2,2,2,1', 'Two layers fit 0.5 s');
  assert.equal(await submissions(65, () => 900), ones, 'One layer is the least, also at the end');
  assert.equal(await submissions(65, (layer) => (layer === 0 ? 400 : 50)), '1,1,4,4,2', 'A pause in the first wait costs one short submission');
  assert.equal(await submissions(65, (layer) => (layer === 2 ? 700 : 50)), '1,4,2,4,1', 'So does one in a later wait');
  assert.equal(await submissions(65, (layer) => (layer < 5 ? 50 : 300)), '1,4,4,1,1,1', 'A GPU that becomes slower gets fewer');
  const hybrid = Array.from({ length: 12 }, (_, layer) => (layer % 4 === 3 ? 'full_attention' : 'linear_attention'));
  assert.equal(await submissions(65, (layer) => (layer % 4 === 3 ? 240 : 10), { layerTypes: hybrid }), '1,2,1,4,4', 'A new kind goes by itself, then the sum counts');
  assert.equal(await submissions(65, (layer) => (layer % 4 === 3 ? 495 : 10), { layerTypes: hybrid }), '1,2,1,3,1,3,1', 'A slow kind goes by itself, the others stay together');
  assert.equal(await submissions(65, () => 10, { layerTypes: hybrid.map((_, layer) => (layer === 11 ? 'odd' : 'same')) }), '1,4,4,2,1', 'A new kind goes by itself at the end too');
  assert.equal(await submissions(64, () => 900, { layerTypes: hybrid }), '4,4,4', 'Short prompts are submitted as configured');
  assert.equal(await submissions(65, () => 10, { session: { prefillChunkLayers: 2 } }), '1,2,2,2,2,2,1', 'Never more than configured');
  assert.equal(await submissions(65, () => 900, { policy: { id: 'three', chunkLayers: 3 } }), ones, 'A policy is limited too');
  assert.equal(await submissions(65, () => 900, { session: { prefillChunkSubmitMode: 'async' } }), '4,4,4', 'Async: as the caller set it');
  assert.equal(await submissions(65, () => 900, { policy: { id: 'a', chunkSubmitMode: 'async' } }), '4,4,4', "A policy's async counts, not the session's sync");
  assert.equal(await submissions(65, () => 900, { session: { prefillChunkSubmitMode: 'async' }, policy: { id: 's', chunkSubmitMode: 'sync' } }), ones, "And a policy's sync");
  const pace = createPrefillPace(65, hybrid);
  pace.record(3, 4, 300);
  assert.equal(pace.isFull(4, 1), true, 'A group with untimed kinds counts whole for each of them');
  for (const [name, clock] of Object.entries({ 'stands still': () => 5, 'runs backwards': (now) => -now, 'gives no number': () => NaN })) {
    assert.equal(await submissions(65, () => 10, { clock }), ones, `A clock that ${name}`);
  }

  // Token-chunk live switch: start at 128 tokens, switch at boundary to 32 tokens.
  probe.tokenChunks = [];
  host._state.currentSeqLen = 0;
  host._state.modelConfig.numLayers = 2;
  host._state.runtimeConfig.inference.session.prefillTokenChunkSize = 128;
  host._state.prefillSchedulingPolicy = normalizePrefillSchedulingPolicy({
    id: 'throughput-tokens',
    tokenChunkSize: 128,
    chunkLayers: 2,
    chunkSubmitMode: 'sync',
    yieldBetweenChunks: 'none',
  });

  const tokenBoundaries = [];
  const promptIds = Array.from({ length: 256 }, (_, i) => i % 16);
  await _prefillInputIdsToLogits.call(host, promptIds, {
    _returnGpuLogits: true,
    onPrefillChunkBoundary(event) {
      if (event.kind === 'token-chunk') {
        tokenBoundaries.push(event);
        if (event.tokenOffset === 128) {
          host._state.prefillSchedulingPolicy = normalizePrefillSchedulingPolicy({
            id: 'interactive-tokens',
            tokenChunkSize: 32,
            chunkLayers: 1,
            chunkSubmitMode: 'sync',
            yieldBetweenChunks: 'macrotask',
          });
        }
      }
    },
  });

  assert.deepEqual(probe.tokenChunks, [128, 32, 32, 32, 32], 'Remaining token chunks shrink from 128 to 32 mid-prompt');
  assert.deepEqual(tokenBoundaries.map((b) => b.tokenOffset), [128, 160, 192, 224]);
  assert.equal(active.size, 0, 'No leaked buffers across token-chunk policy switch');
} finally {
  hooks.deregister();
  delete globalThis.prefillPolicySwitchProbe;
}

console.log('prefill-live-policy-switch.test: ok');
