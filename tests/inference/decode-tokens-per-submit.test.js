import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import { installNodeFileFetchShim } from '../../src/tooling/node-file-fetch.js';
import { PARAM_CATEGORIES } from '../../src/config/param-categories.js';
import { validateCallTimeOptions, validateRuntimeConfig } from '../../src/config/param-validator.js';
import { createDopplerConfig } from '../../src/config/schema/index.js';
import { applyModelBatchingRuntimeDefaults } from '../../src/inference/pipelines/text/loading/model-load.js';
import {
  compileExecutionPlanState,
  resolveExecutionSessionPlan,
  isBatchDecodeEnabled,
} from '../../src/inference/pipelines/text/execution/execution-plan.js';
import { summarizeExecutionPlan } from '../../src/inference/pipelines/text/policy/generator-decode-policy.js';
import { resolveDecodeCadence } from '../../src/tooling/browser-harness/request.js';

installNodeFileFetchShim();

// 1) Param category & validation across param-validator, model-load, and execution-plan.
assert.equal(PARAM_CATEGORIES.tokensPerSubmit, 'session');
assert.throws(
  () => validateCallTimeOptions({ tokensPerSubmit: 1 }),
  /tokensPerSubmit.*session param/i
);

const invalidValues = [0, -1, 1.5, '1', Number.NaN, Number.POSITIVE_INFINITY, true, {}, Number.MAX_SAFE_INTEGER + 1];

for (const value of invalidValues) {
  const cfgDecodeLoop = createDopplerConfig().runtime;
  cfgDecodeLoop.inference.session.decodeLoop = { tokensPerSubmit: value };
  assert.throws(
    () => validateRuntimeConfig(cfgDecodeLoop),
    /runtime\.inference\.session\.decodeLoop\.tokensPerSubmit must be a positive integer or null/
  );

  const cfgBatching = createDopplerConfig().runtime;
  cfgBatching.inference.batching = { tokensPerSubmit: value };
  assert.throws(
    () => validateRuntimeConfig(cfgBatching),
    /runtime\.inference\.batching\.tokensPerSubmit must be a positive integer or null/
  );
}

for (const value of [null, 1, 2, 4, Number.MAX_SAFE_INTEGER]) {
  const cfg = createDopplerConfig().runtime;
  cfg.inference.session.decodeLoop = { tokensPerSubmit: value };
  cfg.inference.batching = { tokensPerSubmit: value };
  assert.doesNotThrow(() => validateRuntimeConfig(cfg));
}

function resolveModelLoad(manifestValue, runtimeValue) {
  const decodeLoop = {
    batchSize: 4,
    stopCheckMode: 'batch',
    readbackInterval: 1,
    readbackMode: 'sequential',
    ...(manifestValue !== undefined ? { tokensPerSubmit: manifestValue } : {}),
  };
  const manifest = { modelId: 'tokens-per-submit-test', inference: { session: { decodeLoop } } };
  const runtime = {
    inference: {
      session: runtimeValue === undefined ? {} : { decodeLoop: { tokensPerSubmit: runtimeValue } },
    },
  };
  return applyModelBatchingRuntimeDefaults(runtime, manifest, null);
}

for (const value of invalidValues) {
  assert.throws(() => resolveModelLoad(value, undefined), /tokensPerSubmit must be a positive integer or null/);
  assert.throws(() => resolveModelLoad(undefined, value), /tokensPerSubmit must be a positive integer or null/);
}
assert.equal(resolveModelLoad(undefined, undefined).inference.session.decodeLoop.tokensPerSubmit, undefined);
assert.equal(resolveModelLoad(undefined, undefined).inference.batching.tokensPerSubmit, undefined);
assert.equal(resolveModelLoad(undefined, 1).inference.session.decodeLoop.tokensPerSubmit, 1);
assert.equal(resolveModelLoad(undefined, 1).inference.batching.tokensPerSubmit, 1);
assert.equal(resolveModelLoad(1, null).inference.session.decodeLoop.tokensPerSubmit, null);
assert.equal(resolveModelLoad(1, null).inference.batching.tokensPerSubmit, null);
assert.equal(resolveModelLoad(2, undefined).inference.session.decodeLoop.tokensPerSubmit, 2);
assert.equal(resolveModelLoad(2, undefined).inference.batching.tokensPerSubmit, 2);

const baseRuntimeForPlan = {
  inference: {
    compute: {
      activationDtype: 'f32',
      rangeAwareSelectiveWidening: { enabled: false, absThreshold: 65500, includeNonFinite: true, onTrigger: 'error' },
    },
    generation: { maxTokens: 128, disableMultiTokenDecode: false },
    session: {
      decodeLoop: {
        batchSize: 4,
        stopCheckMode: 'batch',
        readbackInterval: 1,
        readbackMode: 'sequential',
        ringTokens: 1,
        ringStop: 1,
        ringStaging: 1,
      },
    },
    batching: {
      batchSize: 4,
      stopCheckMode: 'batch',
      readbackInterval: 1,
      readbackMode: 'sequential',
    },
  },
};

const absentPlanState = compileExecutionPlanState({
  runtimeConfig: structuredClone(baseRuntimeForPlan),
  resolvedKernelPath: null,
  kernelPathSource: 'none',
});
assert.equal(absentPlanState.primaryPlan.tokensPerSubmit, null);
assert.equal(resolveExecutionSessionPlan(absentPlanState).tokensPerSubmit, null);
assert.equal(summarizeExecutionPlan(absentPlanState.primaryPlan).tokensPerSubmit, null);

const explicitRuntimeForPlan = structuredClone(baseRuntimeForPlan);
explicitRuntimeForPlan.inference.session.decodeLoop.tokensPerSubmit = 1;
const explicitPlanState = compileExecutionPlanState({
  runtimeConfig: explicitRuntimeForPlan,
  resolvedKernelPath: null,
  kernelPathSource: 'none',
});
assert.equal(explicitPlanState.primaryPlan.tokensPerSubmit, 1);
assert.equal(resolveExecutionSessionPlan(explicitPlanState).tokensPerSubmit, 1);
assert.equal(resolveExecutionSessionPlan(explicitPlanState, { tokensPerSubmit: null }).tokensPerSubmit, null);
assert.equal(resolveExecutionSessionPlan(explicitPlanState, { tokensPerSubmit: 2 }).tokensPerSubmit, 2);
assert.equal(summarizeExecutionPlan(explicitPlanState.primaryPlan).tokensPerSubmit, 1);
assert.throws(
  () => resolveExecutionSessionPlan(explicitPlanState, { tokensPerSubmit: 0 }),
  /tokensPerSubmit must be a positive integer or null/
);
const badPlanRuntime = structuredClone(baseRuntimeForPlan);
badPlanRuntime.inference.session.decodeLoop.tokensPerSubmit = 1.5;
assert.throws(
  () => compileExecutionPlanState({ runtimeConfig: badPlanRuntime, resolvedKernelPath: null, kernelPathSource: 'none' }),
  /tokensPerSubmit must be a positive integer or null/
);

const cadence = resolveDecodeCadence(explicitRuntimeForPlan, {
  primary: summarizeExecutionPlan(explicitPlanState.primaryPlan),
  fallback: null,
  finalActivePlanId: 'primary',
});
assert.equal(cadence.runtimeMirror.decodeLoop.tokensPerSubmit, 1);
assert.equal(cadence.executionPlan.tokensPerSubmit, 1);

// 2) batchSize: 1 alone MUST stay single-token decode even when readbackInterval > 1
//    or tokensPerSubmit is set in the manifest/session.
assert.equal(
  isBatchDecodeEnabled({
    batchSize: 1,
    useGPU: true,
    gpuSamplingAvailable: true,
    disableMultiTokenDecode: false,
    disableCommandBatching: false,
  }),
  false
);

const mergedSingleToken = applyModelBatchingRuntimeDefaults(
  { inference: { session: { decodeLoop: { batchSize: 1 } } } },
  {
    modelId: 'multi-readback-model',
    inference: {
      session: {
        decodeLoop: {
          batchSize: 4,
          stopCheckMode: 'batch',
          readbackInterval: 8,
          readbackMode: 'sequential',
          tokensPerSubmit: 1,
        },
      },
    },
  },
  null
);
assert.equal(mergedSingleToken.inference.session.decodeLoop.batchSize, 1);
assert.equal(mergedSingleToken.inference.session.decodeLoop.readbackInterval, 8);
assert.equal(mergedSingleToken.inference.session.decodeLoop.tokensPerSubmit, 1);
assert.equal(
  isBatchDecodeEnabled({
    batchSize: mergedSingleToken.inference.session.decodeLoop.batchSize,
    useGPU: true,
    gpuSamplingAvailable: true,
    disableMultiTokenDecode: false,
    disableCommandBatching: false,
  }),
  false
);

// 3) Real _runDecodeLoop + real generateNTokensGPU submit/readback counts & stop-token parity
//    (CPU-backed fake GPU buffers via registerHooks; zero GPU required).
const prevGPUBufferUsage = globalThis.GPUBufferUsage;
const prevGPUMapMode = globalThis.GPUMapMode;
globalThis.GPUBufferUsage = globalThis.GPUBufferUsage ?? {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
};
globalThis.GPUMapMode = globalThis.GPUMapMode ?? { READ: 0x0001 };

const batchGenUrl = new URL('../../src/inference/pipelines/text/generator/decode/batch-generation.js', import.meta.url).href;
const decodeLoopUrl = new URL('../../src/inference/pipelines/text/generator/decode/decode-loop.js', import.meta.url).href;
const hookOwners = new Set([batchGenUrl, decodeLoopUrl]);

const probe = (globalThis.__tokensPerSubmitTestProbe = {
  device: null,
  nextToken: () => 5,
  stats: null,
});

const stubModules = {
  '../../../../../gpu/device.js': `
    export const getDevice = () => globalThis.__tokensPerSubmitTestProbe.device;
    export const setTrackSubmits = () => {};
  `,
  '../../../../../gpu/uniform-cache.js': `
    export const getUniformCache = () => ({ flushPendingDestruction() {} });
  `,
  '../../../../../gpu/command-recorder.js': `
    export class CommandRecorder {}
    function makeRecorder() {
      let partialSubmits = 0;
      let finalSubmits = 0;
      let ops = 0;
      const encoder = {
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          dst.__bytes.set(src.__bytes.subarray(srcOff, srcOff + size), dstOff);
        },
      };
      return {
        getEncoder() { return encoder; },
        trackTemporaryBuffer() {},
        submitPartial() {
          partialSubmits += 1;
          globalThis.__tokensPerSubmitTestProbe.stats.partialSubmits += 1;
          globalThis.__tokensPerSubmitTestProbe.stats.totalSubmits += 1;
        },
        submit() {
          finalSubmits += 1;
          globalThis.__tokensPerSubmitTestProbe.stats.finalSubmits += 1;
          globalThis.__tokensPerSubmitTestProbe.stats.totalSubmits += 1;
        },
        async completeDeferredCleanup() {},
        async abort() {},
        getSubmitLatencyMs() { return 0; },
        getStats() {
          return {
            opCount: ops,
            computePassCount: ops,
            opLabelCounts: {},
            submissionCount: partialSubmits + finalSubmits,
          };
        },
      };
    }
    export const createCommandRecorder = () => makeRecorder();
    export const createProfilingRecorder = () => makeRecorder();
  `,
  '../../embedding/embed.js': `
    export const embed = async () => ({ buffer: { __dopplerFakeGPUBuffer: true, size: 16 }, dtype: 'f32', shape: [1, 4] });
  `,
  '../../execution/layer.js': `
    export const hasConvLayers = () => false;
    export const processLayer = async (_l, hidden) => hidden;
  `,
  '../../per-layer/per-layer-inputs.js': `
    export const preparePerLayerInputs = async () => null;
    export const prefetchPerLayerRow = () => {};
    export const hasRangeBackedPerLayerInputEmbeddings = () => false;
    export const hasGpuSplitPerLayerInputEmbeddings = () => false;
    export const getPleHotVocabularyRuntime = () => null;
    export const createPleBufferCache = () => null;
  `,
  '../../logits/index.js': `
    export const recordLogitsGPU = async () => ({ logitsBuffer: { __dopplerFakeGPUBuffer: true, size: 64 }, vocabSize: 256, logitsDtype: 'f32' });
    export const recordGreedyLmHeadArgmaxGPU = async (_rec, _h, _n, _w, _cfg, opts) => {
      const tok = globalThis.__tokensPerSubmitTestProbe.nextToken();
      new Uint32Array(opts.outputBuffer.__bytes.buffer)[opts.outputIndex] = tok;
    };
  `,
  '../../../../../gpu/kernels/sample.js': `
    export const isGPUSamplingAvailable = () => true;
    export const recordArgmax = async (_rec, _logits, _vocab, opts) => {
      const tok = globalThis.__tokensPerSubmitTestProbe.nextToken();
      new Uint32Array(opts.outputBuffer.__bytes.buffer)[opts.outputIndex] = tok;
    };
    export const recordGPUSample = recordArgmax;
  `,
};

const hooks = registerHooks({
  resolve(specifier, context, next) {
    if (hookOwners.has(context.parentURL) && stubModules[specifier]) {
      return {
        url: 'data:text/javascript,' + encodeURIComponent(stubModules[specifier]),
        shortCircuit: true,
      };
    }
    return next(specifier, context);
  },
});

function createFakeDevice(stats) {
  return {
    features: new Set(),
    limits: {
      maxStorageBufferBindingSize: 1048576,
      maxBufferSize: 1048576,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupStorageSize: 16384,
    },
    queue: {
      writeBuffer(buf, offset, data) {
        const src = ArrayBuffer.isView(data)
          ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
          : new Uint8Array(data);
        buf.__bytes.set(src, offset);
      },
      submit() {},
    },
    createBuffer({ size }) {
      const bytes = new Uint8Array(size);
      return {
        __dopplerFakeGPUBuffer: true,
        __bytes: bytes,
        size,
        async mapAsync() {
          stats.readbacks += 1;
        },
        getMappedRange(offset = 0, len = size - offset) {
          return bytes.buffer.slice(offset, offset + len);
        },
        unmap() {},
        destroy() {},
      };
    },
  };
}

try {
  const { generateNTokensGPU } = await import(batchGenUrl);
  const { _runDecodeLoop } = await import(decodeLoopUrl);

  async function runDecodeScenario({
    batchSize,
    readbackInterval = 1,
    tokensPerSubmit,
    maxTokens = 128,
    tokenGenerator,
    stopTokenIds = [106],
    eosToken = 1,
  }) {
    const stats = { partialSubmits: 0, finalSubmits: 0, totalSubmits: 0, readbacks: 0, singleTokenCalls: 0 };
    probe.stats = stats;
    probe.device = createFakeDevice(stats);
    let stepIndex = 0;
    probe.nextToken = () => tokenGenerator(stepIndex++);

    const runtimeConfig = createDopplerConfig().runtime;
    runtimeConfig.inference.generation.maxTokens = maxTokens;
    runtimeConfig.inference.sampling = {
      ...runtimeConfig.inference.sampling,
      temperature: 0,
      topK: 1,
      topP: 1,
      greedyThreshold: 0.01,
      repetitionPenalty: 1.0,
      presencePenalty: 0,
      repetitionPenaltyWindow: 64,
    };
    runtimeConfig.inference.batching = {
      batchSize,
      stopCheckMode: 'batch',
      readbackInterval,
      ...(tokensPerSubmit !== undefined ? { tokensPerSubmit } : {}),
      ringTokens: null,
      ringStop: null,
      ringStaging: null,
    };
    runtimeConfig.inference.session = {
      ...runtimeConfig.inference.session,
      usePreparedDecodeWorkspace: false,
      decodeLoop: {
        batchSize,
        stopCheckMode: 'batch',
        readbackInterval,
        readbackMode: 'sequential',
        ...(tokensPerSubmit !== undefined ? { tokensPerSubmit } : {}),
      },
    };

    const embedBuf = { __dopplerFakeGPUBuffer: true, size: 64 };
    const state = {
      useGPU: true,
      modelConfig: {
        hiddenSize: 4,
        vocabSize: 256,
        numLayers: 1,
        layerTypes: ['full_attention'],
        stopTokenIds,
        finalLogitSoftcapping: null,
        scaleEmbeddings: false,
        embeddingScale: 1,
        embeddingNormalization: null,
      },
      runtimeConfig,
      weights: new Map([['embed', embedBuf], ['lm_head', embedBuf]]),
      kvCache: { layout: 'contiguous' },
      currentSeqLen: 1,
      decodeStepCount: 0,
      batchingStats: {
        batchedForwardCalls: 0,
        unbatchedForwardCalls: 0,
        totalBatchedTimeMs: 0,
        totalUnbatchedTimeMs: 0,
        gpuSubmissions: 0,
      },
      stats: {},
      tokenizer: {
        getSpecialTokens: () => ({ eos: eosToken, pad: 0 }),
        decode: (ids) => ids.map((t) => `[${t}]`).join(''),
      },
    };
    const helpers = {
      buildLayerContext: () => ({ stats: state.stats, decodeBuffers: null }),
      getLogitsWeights: () => ({}),
      getLogitsConfig: () => ({}),
      releaseSharedAttentionState() {},
    };
    const pipeline = {
      _state: state,
      _hasFinitenessFallbackWindow: () => false,
      _consumeFinitenessFallbackToken() {},
      _shouldUseFinitenessFallback: () => false,
      _recordStopReason(reason, tokenId) {
        state.stats.stopReason = reason;
        state.stats.stopTokenId = tokenId;
      },
      async _generateNTokensGPU(startToken, count, currentIds, batchOpts) {
        return generateNTokensGPU(state, startToken, count, currentIds, batchOpts, helpers);
      },
      async _decodeNextTokenViaLogits() {
        stats.singleTokenCalls += 1;
        state.currentSeqLen += 1;
        return probe.nextToken();
      },
    };
    const executionPlan = {
      batchSize,
      readbackInterval,
      ...(tokensPerSubmit !== undefined ? { tokensPerSubmit } : {}),
      stopCheckMode: 'batch',
      readbackMode: 'sequential',
      disableMultiTokenDecode: false,
      disableCommandBatching: false,
      maxBatchDecodeTokens: null,
      maxTokens,
      activationDtype: 'f32',
    };
    const opts = {
      maxTokens,
      temperature: 0,
      topK: 1,
      topP: 1,
      seed: 1,
      promptTokenCount: 1,
      stopSequences: [],
      suppressTokenIds: [],
      speculation: null,
      executionPlan,
    };
    const ids = [2];
    const emitted = [];
    const onBatchSizes = [];
    for await (const tok of _runDecodeLoop.call(
      pipeline,
      ids,
      opts,
      { onBatch: (batch) => onBatchSizes.push(batch.length) },
      { stopTokenIds, eosToken, stopSequenceStart: 1, decodeToken: String, emitMode: 'token' }
    )) {
      emitted.push(tok);
    }
    return { emitted, ids, onBatchSizes, state, stats };
  }

  // 3a) Absent vs null vs tokensPerSubmit=1 (127/32) vs tokensPerSubmit=2 (64/32) vs tokensPerSubmit=8 (32/32)
  const seqToken = (idx) => 10 + (idx % 80);
  const resAbsent = await runDecodeScenario({ batchSize: 4, readbackInterval: 1, tokensPerSubmit: undefined, maxTokens: 128, tokenGenerator: seqToken });
  const resNull = await runDecodeScenario({ batchSize: 4, readbackInterval: 1, tokensPerSubmit: null, maxTokens: 128, tokenGenerator: seqToken });
  const resTps1 = await runDecodeScenario({ batchSize: 4, readbackInterval: 1, tokensPerSubmit: 1, maxTokens: 128, tokenGenerator: seqToken });
  const resTps2 = await runDecodeScenario({ batchSize: 4, readbackInterval: 1, tokensPerSubmit: 2, maxTokens: 128, tokenGenerator: seqToken });
  const resTps8 = await runDecodeScenario({ batchSize: 4, readbackInterval: 1, tokensPerSubmit: 8, maxTokens: 128, tokenGenerator: seqToken });

  assert.equal(resAbsent.emitted.length, 127);
  assert.deepEqual(resNull.emitted, resAbsent.emitted);
  assert.deepEqual(resTps1.emitted, resAbsent.emitted);
  assert.deepEqual(resTps2.emitted, resAbsent.emitted);
  assert.deepEqual(resTps8.emitted, resAbsent.emitted);

  // Absent and null: unchanged 32 submits (0 partial + 32 final), 32 readbacks.
  assert.equal(resAbsent.stats.partialSubmits, 0);
  assert.equal(resAbsent.stats.totalSubmits, 32);
  assert.equal(resAbsent.stats.readbacks, 32);
  assert.equal(resAbsent.state.batchingStats.gpuSubmissions, 32);
  assert.equal(resNull.stats.partialSubmits, 0);
  assert.equal(resNull.stats.totalSubmits, 32);
  assert.equal(resNull.stats.readbacks, 32);

  // tokensPerSubmit=1 with 4x1: exact C submit pattern (127 submits = 95 partial + 32 final, 32 readbacks).
  assert.equal(resTps1.stats.partialSubmits, 95);
  assert.equal(resTps1.stats.finalSubmits, 32);
  assert.equal(resTps1.stats.totalSubmits, 127);
  assert.equal(resTps1.stats.readbacks, 32);
  assert.equal(resTps1.state.batchingStats.gpuSubmissions, 127);
  assert.equal(resTps1.state.batchingStats.batchedForwardCalls, 32);
  // Caller's batchSize=4 delivery chunking is preserved for onBatch.
  assert.deepEqual(resTps1.onBatchSizes, resAbsent.onBatchSizes);

  // tokensPerSubmit=2 with 4x1: exact B submit pattern (64 submits = 32 partial + 32 final, 32 readbacks).
  assert.equal(resTps2.stats.partialSubmits, 32);
  assert.equal(resTps2.stats.finalSubmits, 32);
  assert.equal(resTps2.stats.totalSubmits, 64);
  assert.equal(resTps2.stats.readbacks, 32);
  assert.equal(resTps2.state.batchingStats.gpuSubmissions, 64);

  // tokensPerSubmit > group size (8 > 4): no partial submits, 32 submits / 32 readbacks.
  assert.equal(resTps8.stats.partialSubmits, 0);
  assert.equal(resTps8.stats.totalSubmits, 32);
  assert.equal(resTps8.stats.readbacks, 32);

  // 3b) batchSize=1 alone (even with readbackInterval=8 and tokensPerSubmit=1) stays single-token decode.
  const resSingle = await runDecodeScenario({
    batchSize: 1,
    readbackInterval: 8,
    tokensPerSubmit: 1,
    maxTokens: 6,
    tokenGenerator: seqToken,
  });
  assert.equal(resSingle.state.stats.decodeMode, 'single-token');
  assert.equal(resSingle.state.stats.batchGuardReason, 'batch-size-1');
  assert.equal(resSingle.stats.singleTokenCalls, 5);
  assert.equal(resSingle.state.batchingStats.batchedForwardCalls, 0);
  assert.deepEqual(resSingle.emitted, [10, 11, 12, 13, 14]);

  // 3c) Stop token at positions 1, 2, 3 (0-indexed 0, 1, 2) of a 4-token group:
  //     identical tokens, ids, currentSeqLen, stopReason, and stopTokenId across absent, null, 2, 1, and single-token.
  for (const stopPos of [1, 2, 3]) {
    // Stop appears in the second group (group 0 emits 4 tokens; group 1 has stop at 1-based position stopPos).
    const stopStepIdx = 4 + (stopPos - 1);
    const makeGen = () => (idx) => (idx === stopStepIdx ? 106 : 20 + idx);
    const expectedSingle = await runDecodeScenario({
      batchSize: 1,
      readbackInterval: 1,
      tokensPerSubmit: undefined,
      maxTokens: 16,
      tokenGenerator: makeGen(),
    });
    for (const tps of [undefined, null, 2, 1]) {
      const actual = await runDecodeScenario({
        batchSize: 4,
        readbackInterval: 1,
        tokensPerSubmit: tps,
        maxTokens: 16,
        tokenGenerator: makeGen(),
      });
      assert.deepEqual(actual.emitted, expectedSingle.emitted, `stopPos=${stopPos} tps=${tps} emitted`);
      assert.deepEqual(actual.ids, expectedSingle.ids, `stopPos=${stopPos} tps=${tps} ids`);
      assert.equal(actual.state.currentSeqLen, expectedSingle.state.currentSeqLen, `stopPos=${stopPos} tps=${tps} seqLen`);
      assert.equal(actual.state.stats.stopReason, 'stop-token', `stopPos=${stopPos} tps=${tps} stopReason`);
      assert.equal(actual.state.stats.stopTokenId, 106, `stopPos=${stopPos} tps=${tps} stopTokenId`);
      assert.equal(actual.stats.readbacks, 2, `stopPos=${stopPos} tps=${tps} readbacks`);
      const expectedSubmits = tps === 1 ? 8 : (tps === 2 ? 4 : 2);
      assert.equal(actual.stats.totalSubmits, expectedSubmits, `stopPos=${stopPos} tps=${tps} submits`);
    }
  }

  // 3d) Direct invalid tokensPerSubmit passed to generateNTokensGPU fails fast.
  const directState = {
    modelConfig: { layerTypes: ['full_attention'] },
    runtimeConfig: {
      inference: {
        sampling: {},
        batching: { batchSize: 4, readbackInterval: 1, stopCheckMode: 'batch' },
      },
    },
    weights: new Map(),
    batchingStats: { batchedForwardCalls: 0, totalBatchedTimeMs: 0, gpuSubmissions: 0 },
    stats: {},
  };
  await assert.rejects(
    () => generateNTokensGPU(
      directState,
      2,
      4,
      [2],
      { executionPlan: { batchSize: 4, readbackInterval: 1, stopCheckMode: 'batch', tokensPerSubmit: 0 } },
      {}
    ),
    /tokensPerSubmit must be a positive integer or null/
  );
} finally {
  hooks.deregister();
  delete globalThis.__tokensPerSubmitTestProbe;
  if (prevGPUBufferUsage === undefined) delete globalThis.GPUBufferUsage;
  else globalThis.GPUBufferUsage = prevGPUBufferUsage;
  if (prevGPUMapMode === undefined) delete globalThis.GPUMapMode;
  else globalThis.GPUMapMode = prevGPUMapMode;
}

console.log('decode-tokens-per-submit: passed');
