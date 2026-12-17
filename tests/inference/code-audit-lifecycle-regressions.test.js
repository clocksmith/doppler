import assert from 'node:assert/strict';
import { test } from 'node:test';
import { PipelineGenerator } from '../../src/inference/pipelines/text/generator/generator.js';
import { InferencePipeline } from '../../src/inference/pipelines/text/pipeline.js';
import { applyPipelineContexts, releasePipelineContextGlobals } from '../../src/inference/pipelines/context.js';
import { scopePipelineShaders } from '../../src/inference/pipelines/shader-scoped-pipeline.js';
import { createShaderSourceScope } from '../../src/gpu/kernels/shader-source-scope.js';
import { createSessionController } from '../../src/client/runtime/session-controller.js';
import { generateDecodedTokenIds } from '../../src/inference/generation-output.js';
import { releaseConvLayerStates } from '../../src/inference/pipelines/text/execution/ops.js';
import { BundledTokenizer } from '../../src/inference/tokenizers/bundled.js';
import { destroyDevice } from '../../src/gpu/device.js';

// D1 + D4: bias floor preservation and isGenerating failure recovery.
test('PipelineGenerator preserves bias flags and recovers isGenerating on throw', () => {
  const gen = Object.create(PipelineGenerator.prototype);
  const state = {
    stats: {},
    batchingStats: {},
    weights: new Map([['lm_head_bias', new Float32Array([1])]]),
    executionPlanState: {
      activePlanId: 'primary',
      primaryPlan: { id: 'primary', kernelPathId: null, kernelPathSource: 'none', activationDtype: 'f16' },
      fallbackPlan: null,
    },
    resolvedKernelPath: null,
    kernelPathSource: 'none',
    runtimeConfig: { shared: { harness: { mode: 'none' } } },
    manifest: { modelId: 'test' },
    modelConfig: { hyperConnections: false },
    operatorDiagnostics: null,
    isGenerating: false,
  };
  gen._state = state;
  gen._resetReplayPrefillRuntimeState = () => {};

  gen._resetDecodeRuntimeState();
  assert.equal(state.disableRecordedLogits, true);
  assert.equal(state.disableFusedDecode, true);

  state.weights.delete('lm_head_bias');
  gen._resetDecodeRuntimeState();
  assert.equal(state.disableRecordedLogits, false);
  assert.equal(state.disableFusedDecode, false);

  assert.throws(
    () => gen.beginGeneration({}, { diagnostics: { enabled: true, captureConfig: { defaultLevel: 'invalid-level' } } }),
    /captureConfig|level/i
  );
  assert.equal(state.isGenerating, false, 'beginGeneration failure must not wedge isGenerating');

  state.isGenerating = true;
  state.operatorDiagnostics = {
    emitter: {
      getTimeline() { throw new Error('timeline failure'); },
    },
  };
  assert.throws(() => gen.finishGeneration({}, 0, [], 0), /timeline failure/);
  assert.equal(state.isGenerating, false, 'finishGeneration throw must still clear isGenerating');
});

// D2: generateDecodedTokenIds fallback branch forwards onThinking.
test('generateDecodedTokenIds fallback branch forwards onThinking', async () => {
  const tokenizer = new BundledTokenizer({ vocabSize: 0, deferSpecialTokens: true, addBosToken: false, addEosToken: false });
  const markers = ['<think>', '</think>', '<eos>'];
  tokenizer.load({
    model: {
      type: 'BPE',
      vocab: {
        ...Object.fromEntries(Array.from({ length: 256 }, (_, i) => [`<0x${i.toString(16).padStart(2, '0')}>`, i])),
        ...Object.fromEntries(markers.map((t, i) => [t, 256 + i])),
      },
      merges: [],
      byte_fallback: true,
    },
    pre_tokenizer: { type: 'ByteLevel', add_prefix_space: false },
    added_tokens: markers.map((content, i) => ({ id: 256 + i, content, special: true })),
  });
  const contract = {
    schema: 'doppler.reasoning-output/v1',
    openingToken: { id: 256, text: '<think>' },
    closingToken: { id: 257, text: '</think>' },
  };
  const ids = [256, 65, 257, 66, 258];
  const pipeline = {
    tokenizer,
    modelConfig: { reasoningOutput: contract, stopTokenIds: [258] },
    getStats: () => ({ stopReason: 'stop-token' }),
    async generateTokenIds() {
      // Simulate no token streaming (0 tokens streamed) to exercise fallback decode branch.
      return { tokenIds: ids, inputTokenIds: [1], stats: { stopReason: 'stop-token' } };
    },
  };
  let capturedThinking = '';
  const result = await generateDecodedTokenIds(pipeline, 'hi', {
    onThinking(chunk) { capturedThinking += chunk; },
  });
  assert.equal(result.outputText, 'B');
  assert.equal(capturedThinking, 'A');
  assert.equal(result.thinkingText, 'A');
});

// D3: applyPipelineContexts preserves capabilities, platformConfig, and adapterInfo on gpuContext.
test('applyPipelineContexts preserves probed GPU metadata on target.gpuContext', () => {
  const fakeDevice = {
    features: new Set(),
    limits: { maxStorageBufferBindingSize: 1024 },
    queue: { submit() {}, async onSubmittedWorkDone() {} },
    createBuffer() {},
    createBindGroup() {},
    createShaderModule() {},
    destroy() {},
  };
  const target = {};
  const capabilities = { hasF16: false, hasSubgroups: false, hasTimestampQuery: false };
  const platformConfig = { id: 'test-platform' };
  const adapterInfo = { vendor: 'test-vendor', architecture: 'test-arch', device: 'test-dev', description: '' };
  const { restore } = applyPipelineContexts(target, {
    gpu: { device: fakeDevice, capabilities, platformConfig, adapterInfo },
  }, { assignGpuContext: true });
  try {
    assert.deepEqual(target.gpuContext.capabilities, capabilities);
    assert.deepEqual(target.gpuContext.platformConfig, platformConfig);
    assert.deepEqual(target.gpuContext.adapterInfo, adapterInfo);
  } finally {
    restore();
    releasePipelineContextGlobals();
    destroyDevice();
  }
});

// D5: applyKVCacheSnapshot preserves old kvCache on rejected linearAttention, and releaseConvLayerStates cleans up.
test('applyKVCacheSnapshot validates linearAttention before mutating or destroying existing cache', () => {
  const pipeline = Object.create(InferencePipeline.prototype);
  let oldDestroyed = false;
  let newDestroyed = false;
  const oldCache = { destroy() { oldDestroyed = true; } };
  pipeline.kvCache = oldCache;
  pipeline.currentSeqLen = 5;
  pipeline.modelConfig = { hyperConnections: false, layerTypes: ['linear_attention'] };
  assert.throws(() => pipeline.applyKVCacheSnapshot({
    cache: { clone() { return { destroy() { newDestroyed = true; } }; } },
    seqLen: 10,
    linearAttention: null,
  }), /linear_attention/);
  assert.equal(pipeline.kvCache, oldCache);
  assert.equal(oldDestroyed, false);
  assert.equal(newDestroyed, false);
  assert.equal(pipeline.currentSeqLen, 5);
  assert.doesNotThrow(() => releaseConvLayerStates(new Map()));
});

// D8: session-controller coalesces concurrent close(), shader-scoped-pipeline releases sync stream throw.
test('session-controller coalesces concurrent close() and shader-scoped-pipeline handles sync throw', async () => {
  let closeCalls = 0;
  let releaseTeardown;
  const teardownGate = new Promise((r) => { releaseTeardown = r; });
  const controller = createSessionController(
    {},
    { releaseAll() {} },
    { async close() { closeCalls += 1; await teardownGate; } }
  );
  const firstClose = controller.close();
  const secondClose = controller.close();
  let secondResolvedEarly = false;
  secondClose.then(() => { secondResolvedEarly = true; });
  await Promise.resolve();
  assert.equal(secondResolvedEarly, false, 'concurrent close must await active teardown');
  releaseTeardown();
  await Promise.all([firstClose, secondClose]);
  assert.equal(closeCalls, 1);

  let unloaded = false;
  const scoped = scopePipelineShaders({
    generate() { throw new Error('sync stream creation failure'); },
    async unload() { unloaded = true; },
  }, createShaderSourceScope(new Map()));
  await assert.rejects(scoped.generate('hi').next(), /sync stream creation failure/);
  await scoped.unload();
  assert.equal(unloaded, true, 'unload must not deadlock after sync stream setup failure');
});

test('session-controller stops when a stop sequence ends inside a multi-character token', async () => {
  const tokens = ['hello ', 'fooENDbar', 'should-not-generate'];
  const program = {
    reset() {},
    releaseStepResult() {},
    getTokenContract: () => ({ eosTokenId: 99, stopTokenIds: [] }),
    tokenize: () => [0],
    decodeTokens: (ids) => ids.map((id) => tokens[id] ?? '').join(''),
    createIncrementalDecoder: () => ({
      push: (id) => tokens[id] ?? '',
      pendingText: () => '',
      finish: () => '',
    }),
    async close() {},
  };
  let decodeCalls = 0;
  const controller = createSessionController(
    {
      async executePhase(name) {
        if (name === 'prefill') return { results: [{ tokenId: 0, vocabSize: 10 }] };
        decodeCalls += 1;
        return { results: [{ tokenId: decodeCalls, vocabSize: 10 }] };
      },
    },
    { bindSlots() {}, writeSlot() {}, assertDeviceAvailable() {}, releaseTransient() {}, releaseAll() {} },
    program,
  );
  const plan = { memoryLayout: {}, phases: { prefill: [], decode: [] }, tokenSelection: 'gpu' };
  const iter = controller.generateTokens(plan, {
    prompt: 'hi', maxTokens: 5, maxSeqLen: 16, temperature: 0, topK: 1, topP: 1,
    repetitionPenalty: 1, repetitionPenaltyWindow: 0, presencePenalty: 0, useChatTemplate: false,
    stopSequences: ['END'],
  }, { incremental: true });
  const yielded = [];
  let completion;
  while (true) {
    const next = await iter.next();
    if (next.done) { completion = next.value.completion; break; }
    yielded.push(next.value);
  }
  assert.deepEqual(yielded, [0, 1]);
  assert.equal(completion.stopReason, 'stop-sequence');
  assert.equal(decodeCalls, 1);
  await controller.close();
});
