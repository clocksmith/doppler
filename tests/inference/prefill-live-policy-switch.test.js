import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';

import {
  PREFILL_POLICY_INTERACTIVE,
  PREFILL_POLICY_THROUGHPUT,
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
