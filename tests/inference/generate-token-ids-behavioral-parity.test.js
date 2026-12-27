import assert from 'node:assert/strict';
import { installNodeFileFetchShim } from '../../src/tooling/node-file-fetch.js';

installNodeFileFetchShim();

const { PipelineGenerator } = await import("../../src/inference/pipelines/text/generator/generator.js");
const { createDopplerConfig } = await import('../../src/config/schema/index.js');
const { compileExecutionPlanState } = await import("../../src/inference/pipelines/text/execution/execution-plan.js");
const { createLinearAttentionRuntime } = await import("../../src/inference/pipelines/text/linear-attention/linear-attention.js");

// =============================================================================
// Behavioral parity test: generateTokenIds() vs generate()
//
// Constructs a PipelineGenerator with a minimal stub state, overrides the
// GPU-coupled methods (_prefillPromptToLogits, _decodeNextTokenViaLogits) to
// return predictable logits, then verifies both generation surfaces produce
// identical behavior for: EOS, abort, stop sequences, stats, and cleanup.
// =============================================================================

const EOS_TOKEN = 2;
const VOCAB_SIZE = 32;

function makeLogitsForToken(tokenId) {
  const logits = new Float32Array(VOCAB_SIZE);
  logits[tokenId] = 10.0;
  return logits;
}

function createFakeTokenizer() {
  return {
    encode(text) {
      return [1, 5, 7];
    },
    decode(ids, skipSpecial, skipFallback) {
      return ids.map((id) => `[${id}]`).join('');
    },
    createIncrementalDecoder() {
      return {
        push: (id) => `[${id}]`,
        pendingText: () => '',
        finish: () => '',
      };
    },
    getSpecialTokens() {
      return { eos: EOS_TOKEN, pad: 0 };
    },
    getVocabSize() {
      return VOCAB_SIZE;
    },
  };
}

function createMinimalState(overrides = {}) {
  const runtimeConfig = createDopplerConfig({
    runtime: {
      inference: {
        batching: {},
        compute: {
          activationDtype: 'f32',
        },
        generation: {
          maxTokens: overrides.maxTokens ?? 10,
          disableMultiTokenDecode: true,
        },
        session: {
          decodeLoop: {
            batchSize: 1,
            stopCheckMode: 'batch',
            readbackInterval: 1,
            readbackMode: 'sequential',
            ringTokens: 1,
            ringStop: 1,
            ringStaging: 1,
            disableCommandBatching: true,
          },
        },
        sampling: {
          temperature: 0,
          topK: 1,
          topP: 1,
          repetitionPenalty: 1.0,
        },
        chatTemplate: { enabled: false },
      },
    },
  }).runtime;

  const executionPlanState = compileExecutionPlanState({
    runtimeConfig: { inference: runtimeConfig.inference, shared: runtimeConfig.shared },
    resolvedKernelPath: null,
    kernelPathSource: 'none',
  });

  return {
    tokenizer: createFakeTokenizer(),
    kvCache: null,
    linearAttentionRuntime: createLinearAttentionRuntime(),
    convLayerStates: new Map(),
    moeRouter: null,
    speculativeDecoder: null,
    decodeBuffers: null,
    decodeRing: null,
    finitenessBuffer: null,
    emulation: null,
    debugFlags: {},
    decodeStepCount: 0,
    resolvedKernelPath: null,
    kernelPathSource: 'none',
    executionPlanState,
    disableRecordedLogits: false,
    disableFusedDecode: false,
    manifest: null,
    modelConfig: {
      vocabSize: VOCAB_SIZE,
      hiddenSize: 64,
      numHeads: 4,
      headDim: 16,
      numLayers: 2,
      stopTokenIds: overrides.stopTokenIds ?? [EOS_TOKEN],
      chatTemplateType: null,
      layerTypes: null,
    },
    weights: new Map(),
    expertWeights: new Map(),
    isLoaded: true,
    isGenerating: false,
    currentSeqLen: 0,
    currentTokenIds: null,
    runtimeConfig,
    dopplerLoader: null,
    gpuContext: null,
    useGPU: false,
    memoryContext: null,
    storageContext: null,
    stats: {
      prefillTimeMs: 0,
      decodeTimeMs: 0,
      ttftMs: 0,
      prefillTokens: 0,
      decodeTokens: 0,
      memoryUsageBytes: 0,
      tokensGenerated: 0,
      totalTimeMs: 0,
      decodeRecordMs: 0,
      decodeSubmitWaitMs: 0,
      decodeReadbackWaitMs: 0,
      decodeProfileSteps: [],
      attentionInputs: [],
    },
    batchingStats: {
      batchedForwardCalls: 0,
      unbatchedForwardCalls: 0,
      totalBatchedTimeMs: 0,
      totalUnbatchedTimeMs: 0,
      gpuSubmissions: 0,
    },
    baseUrl: null,
    ropeFreqsCos: null,
    ropeFreqsSin: null,
    ropeLocalCos: null,
    ropeLocalSin: null,
    debug: false,
    layerPipelinePlan: null,
    useTiedEmbeddings: false,
    embeddingVocabSize: null,
    embeddingTranspose: false,
    layerRouterWeights: null,
    lora: null,
  };
}

function stubGenerator(gen, tokenSequence) {
  let decodeCallIndex = 0;

  gen._prefillPromptToLogits = async function (_prompt, _opts, _label) {
    const inputIds = [1, 5, 7];
    const logits = makeLogitsForToken(tokenSequence[0]);
    return { inputIds, logits };
  };

  gen._decodeNextTokenViaLogits = async function (_currentIds, _opts) {
    decodeCallIndex++;
    const nextTokenIdx = decodeCallIndex;
    if (nextTokenIdx < tokenSequence.length) {
      return tokenSequence[nextTokenIdx];
    }
    return EOS_TOKEN;
  };
}

// Every public surface retries eligible prefill sampling failures through the
// persistent fallback owner, and propagates unrelated failures with cleanup.
for (const surface of ['generateTokenIds', 'generateTokens', 'generate']) {
  for (const eligible of [true, false]) {
    const state = createMinimalState();
    const generator = new PipelineGenerator(state);
    stubGenerator(generator, [9, EOS_TOKEN]);
    const failure = new Error(eligible ? 'non-finite sample' : 'unrelated sample failure');
    let samples = 0;
    let retries = 0;
    generator._sampleNextTokenFromLogits = () => {
      if (++samples === 1) throw failure;
      return 9;
    };
    generator._shouldUseFinitenessFallback = (error, phase) => {
      assert.equal(error, failure);
      assert.equal(phase, 'prefill-sample');
      return eligible;
    };
    generator._prefill = async inputIds => {
      assert.deepEqual(inputIds, [1, 5, 7]);
      return makeLogitsForToken(9);
    };
    generator._retryWithPersistentFinitenessFallback = async (opts, phase, budget, retry, startSeqLen) => {
      retries++;
      assert.equal(phase, 'prefill-sample');
      assert.equal(budget, opts.maxTokens);
      assert.equal(startSeqLen, 0);
      return retry();
    };
    const run = async () => {
      const options = { useChatTemplate: false, diagnostics: { enabled: true } };
      if (surface === 'generateTokenIds') return (await generator[surface]('fixture', options)).tokenIds;
      const output = [];
      for await (const token of generator[surface]('fixture', options)) output.push(token);
      return output;
    };
    if (eligible) {
      assert.deepEqual(await run(), surface === 'generate' ? ['[9]', '[2]'] : [9, EOS_TOKEN]);
      assert.equal(retries, 1);
    } else {
      await assert.rejects(run, error => error === failure);
      assert.equal(retries, 0);
    }
    assert.equal(state.isGenerating, false);
    assert.equal(state.operatorDiagnostics, null);
    assert.equal(state.stats.operatorDiagnostics.enabled, true);
  }
}
console.log('  ok: shared prefill fallback, diagnostics and failure cleanup');

// Streaming observes the first token, every decode token, and immediate EOS.
for (const sequence of [[9, 10, EOS_TOKEN], [EOS_TOKEN]]) {
  const state = createMinimalState();
  const gen = new PipelineGenerator(state);
  stubGenerator(gen, sequence);
  const observed = [];
  const result = await gen.generateTokenIds('stream', {
    useChatTemplate: false,
    onToken: (id, text) => observed.push({ id, text }),
  });
  assert.deepEqual(observed, result.tokenIds.map((id) => ({ id, text: '' })));
  assert.deepEqual(result.tokenIds, sequence);
}

// A first-token observer failure still releases generation ownership.
{
  const state = createMinimalState();
  const gen = new PipelineGenerator(state);
  stubGenerator(gen, [9, EOS_TOKEN]);
  await assert.rejects(gen.generateTokenIds('stream', {
    useChatTemplate: false,
    onToken() { throw new Error('observer failed'); },
  }), /observer failed/);
  assert.equal(state.isGenerating, false);
  assert.deepEqual((await gen.generateTokenIds('retry', { useChatTemplate: false })).tokenIds, [9, EOS_TOKEN]);
}

// === Test 0: generateTokenIds emits operator diagnostics when requested ===
{
  const state = createMinimalState({ maxTokens: 4 });
  const gen = new PipelineGenerator(state);
  gen._prefillPromptToLogits = async function (_prompt, _opts, _label) {
    state.operatorDiagnostics?.emitter?.emitRecord('embed.out', {
      phase: 'prefill',
      dtype: 'f32',
      shapeSignature: '1x64',
      captureArtifactIds: [],
    });
    return {
      inputIds: [1, 5, 7],
      logits: makeLogitsForToken(EOS_TOKEN),
    };
  };
  const result = await gen.generateTokenIds('test', {
    useChatTemplate: false,
    diagnostics: {
      enabled: true,
    },
  });
  assert.equal(result.tokenIds.length, 1, 'generateTokenIds diagnostics test must stop after first EOS token');
  assert.equal(result.stats.operatorDiagnostics?.recordCount, 1);
  assert.deepStrictEqual(
    result.stats.operatorDiagnostics?.timeline?.map((record) => record.opId),
    ['embed.out']
  );
  assert.equal(state.operatorDiagnostics, null, 'generateTokenIds must clear operatorDiagnostics in finally');
}
console.log('  ok: generateTokenIds diagnostics');

// === Test 1: EOS stop behavior — both paths stop at EOS ===
{
  const tokenSeq = [10, 11, EOS_TOKEN, 99];
  const state1 = createMinimalState({ maxTokens: 20 });
  const gen1 = new PipelineGenerator(state1);
  stubGenerator(gen1, tokenSeq);
  const result1 = await gen1.generateTokenIds('test', { useChatTemplate: false });
  assert.deepStrictEqual(
    result1.tokenIds,
    [10, 11, EOS_TOKEN],
    'generateTokenIds must stop at EOS token'
  );

  const state2 = createMinimalState({ maxTokens: 20 });
  const gen2 = new PipelineGenerator(state2);
  stubGenerator(gen2, tokenSeq);
  for await (const chunk of gen2.generate('test', { useChatTemplate: false })) {
    void chunk;
  }
  // generate() tracks stats.tokensGenerated via _runDecodeLoop
  assert.equal(
    state2.stats.tokensGenerated,
    3,
    'generate() must also produce 3 tokens before EOS stop'
  );
  assert.deepStrictEqual(
    result1.tokenIds.length,
    state2.stats.tokensGenerated,
    'Both paths must generate the same count'
  );
}
console.log('  ok: EOS stop parity');

// === Test 1b: immediate EOS on first sampled token must not decode one extra token ===
{
  const immediateStopSeq = [EOS_TOKEN, 19, 20];
  const state1 = createMinimalState({ maxTokens: 20 });
  const gen1 = new PipelineGenerator(state1);
  stubGenerator(gen1, immediateStopSeq);
  const result1 = await gen1.generateTokenIds('test', { useChatTemplate: false });
  assert.deepStrictEqual(
    result1.tokenIds,
    [EOS_TOKEN],
    'generateTokenIds must stop immediately when the first sampled token is EOS'
  );

  const state2 = createMinimalState({ maxTokens: 20 });
  const gen2 = new PipelineGenerator(state2);
  let yieldedCount = 0;
  stubGenerator(gen2, immediateStopSeq);
  for await (const _ of gen2.generate('test', { useChatTemplate: false })) {
    yieldedCount++;
  }
  assert.equal(yieldedCount, 1, 'generate() must emit only the immediate EOS token');
  assert.equal(state2.stats.tokensGenerated, 1, 'generate() must not decode past an immediate EOS token');
}
console.log('  ok: immediate EOS first-token parity');

// === Test 2: maxTokens cap — both paths respect the limit ===
{
  const neverEnds = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19];
  const state1 = createMinimalState({ maxTokens: 5, stopTokenIds: [] });
  const gen1 = new PipelineGenerator(state1);
  stubGenerator(gen1, neverEnds);
  const result1 = await gen1.generateTokenIds('test', { useChatTemplate: false });
  assert.equal(result1.tokenIds.length, 5, 'generateTokenIds must respect maxTokens');

  const state2 = createMinimalState({ maxTokens: 5, stopTokenIds: [] });
  const gen2 = new PipelineGenerator(state2);
  stubGenerator(gen2, neverEnds);
  for await (const _ of gen2.generate('test', { useChatTemplate: false })) { void _; }
  assert.equal(state2.stats.tokensGenerated, 5, 'generate() must also respect maxTokens');
}
console.log('  ok: maxTokens cap parity');

// === Test 3: Abort signal — both paths stop when aborted ===
{
  const neverEnds = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19];
  const controller = new AbortController();

  const state1 = createMinimalState({ maxTokens: 20, stopTokenIds: [] });
  const gen1 = new PipelineGenerator(state1);
  let callCount1 = 0;
  gen1._prefillPromptToLogits = async () => ({ inputIds: [1, 5, 7], logits: makeLogitsForToken(10) });
  gen1._decodeNextTokenViaLogits = async function (...args) {
    callCount1++;
    if (callCount1 >= 3) controller.abort();
    return neverEnds[callCount1] ?? 19;
  };
  const result1 = await gen1.generateTokenIds('test', { useChatTemplate: false, signal: controller.signal });
  // First token from prefill + some decode tokens before abort kicks in
  assert.ok(result1.tokenIds.length < 20, `generateTokenIds must stop on abort (got ${result1.tokenIds.length})`);
  const abortedLen1 = result1.tokenIds.length;

  const controller2 = new AbortController();
  const state2 = createMinimalState({ maxTokens: 20, stopTokenIds: [] });
  const gen2 = new PipelineGenerator(state2);
  let callCount2 = 0;
  gen2._prefillPromptToLogits = async () => ({ inputIds: [1, 5, 7], logits: makeLogitsForToken(10) });
  gen2._decodeNextTokenViaLogits = async function (...args) {
    callCount2++;
    if (callCount2 >= 3) controller2.abort();
    return neverEnds[callCount2] ?? 19;
  };
  await assert.rejects(async () => {
    for await (const _ of gen2.generate('test', { useChatTemplate: false, signal: controller2.signal })) { void _; }
  }, { name: 'AbortError' });
  const abortedLen2 = state2.stats.tokensGenerated;

  assert.ok(abortedLen2 < 20, `generate() must stop on abort (got ${abortedLen2})`);
  // Both should stop at approximately the same point (within 1 token due to yield timing)
  assert.ok(
    Math.abs(abortedLen1 - abortedLen2) <= 1,
    `Abort parity: generateTokenIds=${abortedLen1}, generate=${abortedLen2}`
  );
}
console.log('  ok: abort signal parity');

// Closing the stream while suspended at a yield must settle this request's
// accounting, even when a previous request produced many more tokens.
for (const abortAfter of [1, 3]) {
  const state = createMinimalState({ maxTokens: 8, stopTokenIds: [] });
  const gen = new PipelineGenerator(state);
  stubGenerator(gen, [10, 11, 12, 13, 14, 15, 16, 17]);
  for await (const _ of gen.generate('previous', { useChatTemplate: false })) { void _; }
  assert.equal(state.stats.tokensGenerated, 8);
  state.stats.batching = { batchedForwardCalls: 999 };
  stubGenerator(gen, [10, 11, 12, 13, 14, 15, 16, 17]);
  const controller = new AbortController();
  let chunks = 0;
  await assert.rejects(async () => {
    for await (const _ of gen.generate('cancel', { useChatTemplate: false, signal: controller.signal })) {
      void _;
      if (++chunks === abortAfter) controller.abort();
    }
  }, { name: 'AbortError' });
  assert.equal(chunks, abortAfter);
  assert.equal(state.stats.tokensGenerated, abortAfter);
  assert.equal(state.stats.decodeTokens, abortAfter - 1);
  assert.equal(state.stats.stopReason, 'aborted');
  assert.deepEqual(state.stats.batching, state.batchingStats);
  assert.equal(state.isGenerating, false);
  stubGenerator(gen, [9, EOS_TOKEN]);
  assert.deepEqual((await gen.generateTokenIds('reuse', { useChatTemplate: false })).tokenIds,
    [9, EOS_TOKEN]);
}
console.log('  ok: streamed cancellation accounting and reuse');

// === Test 4: Stop sequences — both paths respect string stop ===
{
  // Tokens 10, 11, 12 — tokenizer.decode will produce "[10][11][12]"
  // Stop sequence: "[12]"
  const tokenSeq = [10, 11, 12, 13, 14];
  const state1 = createMinimalState({ maxTokens: 20, stopTokenIds: [] });
  const gen1 = new PipelineGenerator(state1);
  stubGenerator(gen1, tokenSeq);
  const result1 = await gen1.generateTokenIds('test', {
    useChatTemplate: false,
    stopSequences: ['[12]'],
  });
  assert.ok(
    result1.tokenIds.includes(12),
    'generateTokenIds must include the stop-sequence trigger token'
  );
  assert.ok(
    result1.tokenIds.length <= 3,
    `generateTokenIds must stop at stop sequence (got ${result1.tokenIds.length})`
  );

  const state2 = createMinimalState({ maxTokens: 20, stopTokenIds: [] });
  const gen2 = new PipelineGenerator(state2);
  stubGenerator(gen2, tokenSeq);
  for await (const _ of gen2.generate('test', { useChatTemplate: false, stopSequences: ['[12]'] })) { void _; }
  assert.ok(
    state2.stats.tokensGenerated <= 3,
    `generate() must also stop at stop sequence (got ${state2.stats.tokensGenerated})`
  );
}
console.log('  ok: stop sequence parity');

// === Test 5: Stats fields set correctly ===
{
  const tokenSeq = [10, 11, EOS_TOKEN];
  const state1 = createMinimalState({ maxTokens: 10 });
  const gen1 = new PipelineGenerator(state1);
  stubGenerator(gen1, tokenSeq);
  const result1 = await gen1.generateTokenIds('test', { useChatTemplate: false });

  assert.ok(Number.isFinite(result1.stats.prefillTimeMs), 'prefillTimeMs must be set');
  assert.ok(Number.isFinite(result1.stats.decodeTimeMs), 'decodeTimeMs must be set');
  assert.ok(Number.isFinite(result1.stats.totalTimeMs), 'totalTimeMs must be set');
  assert.ok(Number.isFinite(result1.stats.ttftMs), 'ttftMs must be set');
  assert.equal(result1.stats.tokensGenerated, 3, 'tokensGenerated must match');
  assert.equal(result1.stats.decodeTokens, 2, 'decodeTokens excludes the prefill-produced token');
  assert.equal(result1.stats.prefillTokens, 3, 'prefillTokens must match input length');
}
console.log('  ok: stats fields');

// === Test 5b: self-speculation honors configured burst tokens ===
{
  const tokenSeq = [10, 11, 12, 13, 14, 15];
  const state = createMinimalState({ maxTokens: 5, stopTokenIds: [] });
  const gen = new PipelineGenerator(state);
  let decodeCallCount = 0;
  gen._prefillPromptToLogits = async function () {
    return { inputIds: [1, 5, 7], logits: makeLogitsForToken(tokenSeq[0]) };
  };
  gen._decodeNextTokenViaLogits = async function () {
    decodeCallCount += 1;
    return tokenSeq[decodeCallCount] ?? EOS_TOKEN;
  };

  const result = await gen.generateTokenIds('test', {
    useChatTemplate: false,
    speculation: {
      mode: 'self',
      tokens: 3,
      verify: 'greedy',
      threshold: null,
      rollbackOnReject: true,
    },
  });

  assert.deepStrictEqual(
    result.tokenIds,
    [10, 11, 12, 13, 14],
    'self-speculation must emit one base token plus the configured speculative burst'
  );
  assert.equal(decodeCallCount, 4, 'self-speculation must decode one base token plus three speculative tokens');
  assert.equal(result.stats.speculationAttempts, 3, 'self-speculation must record one attempt per speculative token');
  assert.equal(result.stats.speculationAccepted, 3, 'self-speculation must record one accept per speculative token');
}
console.log('  ok: self-speculation burst honors configured tokens');

// === Test 6: Cleanup — isGenerating is false after success and after error ===
{
  const state1 = createMinimalState({ maxTokens: 5 });
  const gen1 = new PipelineGenerator(state1);
  stubGenerator(gen1, [10, EOS_TOKEN]);
  await gen1.generateTokenIds('test', { useChatTemplate: false });
  assert.equal(state1.isGenerating, false, 'isGenerating must be false after success');

  const state2 = createMinimalState({ maxTokens: 5 });
  const gen2 = new PipelineGenerator(state2);
  gen2._prefillPromptToLogits = async () => { throw new Error('deliberate prefill failure'); };
  try {
    await gen2.generateTokenIds('test', { useChatTemplate: false });
    assert.fail('should have thrown');
  } catch (e) {
    assert.equal(e.message, 'deliberate prefill failure');
  }
  assert.equal(state2.isGenerating, false, 'isGenerating must be false after error');
}
console.log('  ok: cleanup on success and throw');

// === Test 7: Double-generation guard ===
{
  const state1 = createMinimalState({ maxTokens: 5 });
  state1.isGenerating = true;
  const gen1 = new PipelineGenerator(state1);
  await assert.rejects(
    () => gen1.generateTokenIds('test', { useChatTemplate: false }),
    /Generation already in progress/,
    'generateTokenIds must reject when already generating'
  );
}
console.log('  ok: double-generation guard');

console.log('generate-token-ids-behavioral-parity.test: ok');

// A callback cancellation after the first emitted token outranks a simultaneous
// EOS/stop-token disposition and never enters another decode step.
for (const surface of ['generate', 'generateTokenIds', 'generateWithPrefixKV']) {
  for (const firstToken of [10, EOS_TOKEN]) {
    const state = createMinimalState({ maxTokens: 4 });
    const generator = new PipelineGenerator(state);
    stubGenerator(generator, [firstToken, 11, EOS_TOKEN]);
    generator._prefill = async () => makeLogitsForToken(firstToken);
    let decoded = 0, callbacks = 0;
    const decode = generator._decodeNextTokenViaLogits.bind(generator);
    generator._decodeNextTokenViaLogits = (...args) => { decoded++; return decode(...args); };
    const controller = new AbortController();
    const options = { useChatTemplate: false, signal: controller.signal,
      onToken() { callbacks++; controller.abort(); } };
    if (surface === 'generate') {
      await assert.rejects(async () => {
        for await (const _ of generator.generate('test', options)) { void _; }
      }, { name: 'AbortError' });
    } else if (surface === 'generateWithPrefixKV') {
      const prefix = { cache: { clone: () => ({}) }, seqLen: 0, tokens: [] };
      await assert.rejects(async () => {
        for await (const value of generator.generateWithPrefixKV(prefix, 'test', options)) void value;
      }, { name: 'AbortError' });
    } else await generator.generateTokenIds('test', options);
    assert.equal(callbacks, 1);
    assert.equal(decoded, 0);
    assert.equal(state.stats.stopReason, 'aborted', `${surface} first token ${firstToken}`);
    assert.equal(state.stats.stopTokenId, null);
    assert.equal(state.stats.tokensGenerated, 1);
    assert.equal(state.stats.decodeTokens, 0);
    assert.equal(state.isGenerating, false);
    stubGenerator(generator, [10, EOS_TOKEN]);
    assert.deepEqual((await generator.generateTokenIds('fresh', { useChatTemplate: false })).tokenIds, [10, EOS_TOKEN]);
  }
}
console.log('  ok: first-token callback cancellation disposition and reuse');

// Continuing from a prefix applies the request's own settings to its first token, as an
// ordinary request does. Token 9 is special and the likeliest; token 10 is second.
{
  const run = async (surface, options, chatTemplateType = null) => {
    const state = createMinimalState({ maxTokens: 2 });
    const prompts = [];
    state.modelConfig.chatTemplateType = chatTemplateType;
    Object.assign(state.tokenizer, {
      encode: (text) => { prompts.push(text); return [1, 5, 7]; },
      isSpecialToken: (id) => id === 9,
      getSpecialTokenIds: () => [9],
    });
    const generator = new PipelineGenerator(state);
    generator._prefill = generator._prefillInputIdsToLogits = async () => {
      const logits = new Float32Array(VOCAB_SIZE);
      logits.set([10, 5], 9);
      return logits;
    };
    generator._decodeNextTokenViaLogits = async () => EOS_TOKEN;
    let observed = 0;
    const tokenIds = [];
    const request = { useChatTemplate: chatTemplateType !== null, onLogits: () => { observed++; },
      onToken: (id) => tokenIds.push(id), ...options };
    if (surface === 'generateTokenIds') await generator.generateTokenIds('hi', request);
    else {
      const prefix = { cache: { clone: () => ({}) }, seqLen: 0, tokens: [] };
      for await (const value of generator.generateWithPrefixKV(prefix, 'hi', request)) void value;
    }
    return { tokenIds, observed, prompt: prompts[0] };
  };
  for (const [options, firstToken, template] of [
    [{}, 9],
    [{ suppressSpecialTokens: true }, 10],
    [{ suppressTokenIds: [9] }, 10],
    [{ logitMaskFn: (logits) => { logits[9] = -Infinity; } }, 10],
    [{ temperature: 1, topK: 2, topP: 1, seed: 7 }, undefined],
    [{ thinking: true }, 9, 'qwen'],
    [{ thinking: false }, 9, 'qwen'],
  ]) {
    const ordinary = await run('generateTokenIds', options, template);
    assert.deepEqual(await run('generateWithPrefixKV', options, template), ordinary, JSON.stringify(options));
    assert.equal(ordinary.observed, 1);
    if (firstToken !== undefined) assert.equal(ordinary.tokenIds[0], firstToken);
  }
}
console.log('  ok: a prefix continuation samples its first token like an ordinary request');

// First-token termination must expose the same public disposition as a later
// token. A token stop takes precedence when its decoded text also matches.
for (const surface of ['generate', 'generateTokenIds', 'generateWithPrefixKV']) {
  for (const row of [
    { token: EOS_TOKEN, stopTokenIds: [], stopSequences: [], reason: 'stop-token' },
    { token: 9, stopTokenIds: [9], stopSequences: [], reason: 'stop-token' },
    { token: 10, stopTokenIds: [], stopSequences: ['[10]'], reason: 'stop-sequence' },
    { token: 9, stopTokenIds: [9], stopSequences: ['[9]'], reason: 'stop-token' },
  ]) {
    const state = createMinimalState({ stopTokenIds: row.stopTokenIds });
    const generator = new PipelineGenerator(state);
    stubGenerator(generator, [row.token]);
    generator._prefill = async () => makeLogitsForToken(row.token);
    generator._runDecodeLoop = async function* () { throw Error('Unexpected decode after initial stop'); };
    const options = { useChatTemplate: false, stopSequences: row.stopSequences };
    if (surface === 'generateTokenIds') await generator.generateTokenIds('test', options);
    else {
      const stream = surface === 'generate'
        ? generator.generate('test', options)
        : generator.generateWithPrefixKV({ cache: { clone: () => ({}) }, seqLen: 0, tokens: [] }, 'test', options);
      for await (const value of stream) void value;
    }
    assert.equal(state.stats.stopReason, row.reason, `${surface} first token ${row.token}`);
    assert.equal(state.stats.stopTokenId, row.token);
    assert.equal(state.stats.tokensGenerated, 1);
    assert.equal(state.stats.decodeTokens, 0);
    assert.equal(state.isGenerating, false);
  }
}
console.log('  ok: first-token public stopping classification across generation surfaces');

// generateTokenIds invokes _onPrefillStart before prefill and _onPromptTokenIds
// with the exact inputIds before onToken receives the first token.
{
  const state = createMinimalState();
  const generator = new PipelineGenerator(state);
  stubGenerator(generator, [9, EOS_TOKEN]);
  const events = [];
  const basePrefill = generator._prefillPromptToLogits.bind(generator);
  generator._prefillPromptToLogits = async (...args) => {
    // The real one reports the start once the prompt is known to fit; see context-limit-gpu.test.js.
    args[1]._onPrefillStart?.();
    events.push(['prefill']);
    return basePrefill(...args);
  };
  const result = await generator.generateTokenIds('lifecycle', {
    useChatTemplate: false,
    _onPrefillStart: () => events.push(['onPrefillStart']),
    _onPromptTokenIds: (ids) => events.push(['onPromptTokenIds', [...ids]]),
    onToken: (tokenId, text) => events.push(['onToken', tokenId, text]),
  });
  assert.deepEqual(result.tokenIds, [9, EOS_TOKEN]);
  assert.deepEqual(events, [
    ['onPrefillStart'],
    ['prefill'],
    ['onPromptTokenIds', [1, 5, 7]],
    ['onToken', 9, ''],
    ['onToken', EOS_TOKEN, ''],
  ]);
}
console.log('  ok: generateTokenIds prefill/prompt lifecycle hooks order');
