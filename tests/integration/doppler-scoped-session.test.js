import assert from 'node:assert/strict';
import { test } from 'node:test';

import { createScopedModelSession } from '../../src/client/runtime/scoped-session.js';

test('generation contexts are capability-gated and pass unchanged to the runtime', async () => {
  const context = { getStats: () => ({ cachedTokens: 0 }), close() {} };
  const handle = { supportsGenerationContext: true, createGenerationContext(options) {
    assert.equal(options.maxBytes, 1024); return context;
  }, async *generate(input, options) {
    assert.equal(input, 'prompt'); assert.equal(options.generationContext, context); yield 'answer';
  } };
  const session = createScopedModelSession(handle);
  assert.equal(session.supports('generationContext'), true);
  const created = session.createGenerationContext({ maxBytes: 1024 });
  const events = [];
  for await (const event of session.stream('prompt', { generationContext: created })) events.push(event);
  assert.equal(events.at(-1).outputText, 'answer');
  const unsupported = createScopedModelSession({});
  assert.equal(unsupported.supports('generationContext'), false);
  assert.throws(() => unsupported.createGenerationContext({ maxBytes: 1 }), /does not support/);
});

function makeHandle(overrides = {}) {
  let unloaded = 0;
  const evidence = {
    outputText: 'hello',
    tokenIds: [1, 2],
    resolution: {
      schema: 'doppler.resolution-identity/v1',
      logicalModelId: 'fixture-logical',
      resolvedArtifactVariantId: `sha256:${'a'.repeat(64)}`,
      resolvedExecutionId: `sha256:${'b'.repeat(64)}`,
    },
    runtimeProfile: {
      model: {
        modelId: 'fixture-model',
        manifestHash: 'sha256:manifest',
      },
    },
    runtimeProfileHash: 'sha256:runtime',
    backendIdentityHash: 'sha256:backend',
    backendIdentity: {
      executionPlanId: 'primary',
      kernelPathId: 'fixture-path',
    },
    stats: null,
  };
  const handle = {
    modelId: 'fixture-model',
    manifestHash: 'sha256:manifest',
    manifest: { modelId: 'fixture-model' },
    loaded: true,
    supportsEmbedding: false,
    supportsSequence: false,
    activeLoRA: null,
    deviceInfo: { vendor: 'fixture' },
    advanced: { tokenizeText: () => [1] },
    async generateWithEvidence() {
      return evidence;
    },
    async *generate() {
      yield 'hel';
      yield 'lo';
    },
    async embed() {
      return { embedding: [1, 2] };
    },
    async encodeSequence() {
      return { embedding: [3, 4] };
    },
    async loadLoRA() {},
    async unloadLoRA() {},
    resetGenerationState() {},
    async unload() {
      unloaded += 1;
      handle.loaded = false;
    },
    get unloadCount() {
      return unloaded;
    },
    inspect: {
      async generate(_prompt, options = {}) {
        const modifiesExecution = options.policyId !== 'demo/always-on';
        return {
          schema: 'doppler.model-inspection-receipt/v1',
          policy: {
            id: options.policyId,
            modifiesExecution,
          },
          fingerprint: {
            schema: 'doppler.comparison-fingerprint/v1',
            fullDigest: 'sha256:fingerprint',
            executionPlanId: 'primary',
          },
          outputText: 'hello',
          generatedTokenIds: [1, 2],
          wallTimingMs: 1,
          performanceRepresentative: !modifiesExecution,
          tokens: modifiesExecution ? [{ tokenId: 1, surprisal: 0.5 }] : [],
          quality: modifiesExecution ? { words: [] } : null,
          generationEvidence: evidence,
        };
      },
    },
    ...overrides,
  };
  return handle;
}

test('scoped session exposes explicit capabilities and stable results', async () => {
  const handle = makeHandle();
  const session = createScopedModelSession(handle);
  assert.equal(session.supports('generate'), true);
  assert.equal(session.require('generate'), true);

  const result = await session.generate('prompt');
  assert.equal(result.schema, 'doppler.generation-result/v1');
  assert.equal(result.outputText, 'hello');
  assert.equal(result.observation.executionClassification, 'representative');
  assert.equal(result.observation.executionChanged, false);
  assert.equal(result.resolution.logicalModelId, 'fixture-logical');
  assert.equal(result.resolution.resolvedArtifactVariantId, `sha256:${'a'.repeat(64)}`);
  assert.equal(result.resolution.resolvedExecutionId, `sha256:${'b'.repeat(64)}`);
  assert.equal(result.fingerprint.executionPlanId, 'primary');
  assert.equal(session.logicalModelId, 'fixture-model');
  assert.equal(session.manifest.modelId, 'fixture-model');
});

test('stream emits semantic events instead of return-dependent unions', async () => {
  const session = createScopedModelSession(makeHandle());
  const events = [];
  for await (const event of session.stream('prompt')) events.push(event);
  assert.deepEqual(events.map((event) => event.type), ['text-delta', 'text-delta', 'complete']);
  assert.equal(events.at(-1).outputText, 'hello');
  assert.equal(events.at(-1).completion, null);
});

test('stream yields typed phase events immediately before answer text arrives', async () => {
  let releaseAnswer;
  const answerReady = new Promise((resolve) => { releaseAnswer = resolve; });
  const session = createScopedModelSession(makeHandle({
    async *generate(_input, options = {}) {
      options.onPhase?.('preparing');
      await Promise.resolve();
      options.onPhase?.('thinking');
      await answerReady;
      options.onPhase?.('writing');
      yield 'answer';
    },
  }));
  const stream = session.stream('prompt');
  const first = await stream.next();
  assert.equal(first.done, false);
  assert.deepEqual(first.value, {
    schema: 'doppler.generation-event/v1',
    type: 'phase',
    phase: 'preparing',
    observationPolicyId: 'demo/always-on',
  });
  const second = await stream.next();
  assert.equal(second.done, false);
  assert.equal(second.value.type, 'phase');
  assert.equal(second.value.phase, 'thinking');
  // Thinking was delivered while generation is still blocked before any visible text.
  releaseAnswer();
  const rest = [];
  for await (const event of stream) rest.push(event);
  assert.deepEqual(rest.map((event) => event.type === 'phase' ? `phase:${event.phase}` : event.type), [
    'phase:writing',
    'text-delta',
    'complete',
  ]);
  assert.equal(rest.at(-1).outputText, 'answer');
});

test('stream yields thinking text as its own events, in order and never in the answer', async () => {
  let releaseAnswer;
  const answerReady = new Promise((resolve) => { releaseAnswer = resolve; });
  const observed = [];
  const session = createScopedModelSession(makeHandle({
    async *generate(_input, options = {}) {
      options.onPhase?.('thinking');
      options.onThinking?.('Let me ');
      await Promise.resolve();
      options.onThinking?.('check.');
      await answerReady;
      options.onPhase?.('writing');
      yield 'answer';
    },
  }));
  const stream = session.stream('prompt', { onThinking: (text) => observed.push(text) });
  const head = [];
  for (let i = 0; i < 3; i++) head.push((await stream.next()).value);
  // Both thinking chunks arrive while the answer is still blocked.
  assert.deepEqual(head.map((event) => [event.type, event.phase ?? event.text]),
    [['phase', 'thinking'], ['thinking-delta', 'Let me '], ['thinking-delta', 'check.']]);
  assert.equal(head[1].schema, 'doppler.generation-event/v1');
  releaseAnswer();
  const rest = [];
  for await (const event of stream) rest.push(event);
  assert.deepEqual(rest.map((event) => event.type), ['phase', 'text-delta', 'complete']);
  assert.equal(rest.at(-1).outputText, 'answer');
  assert.equal(rest.at(-1).thinkingText, 'Let me check.');
  assert.deepEqual(observed, ['Let me ', 'check.']);
});

test('scoped session exposes thinking capability and thinkingApplied on complete', async () => {
  const inklingSession = createScopedModelSession(makeHandle({
    manifest: { inference: { chatTemplate: { type: 'inkling2', enabled: true } } },
    advanced: {
      getStats: () => ({ stopReason: 'eos-token', prefillTokens: 3, tokensGenerated: 2, thinkingApplied: true }),
    },
    async *generate() { yield 'ok'; },
  }));
  assert.equal(inklingSession.supports('thinking'), true);
  const events = [];
  for await (const event of inklingSession.stream('prompt', { thinking: true })) events.push(event);
  assert.equal(events.at(-1).thinkingApplied, true);

  const llamaSession = createScopedModelSession(makeHandle({
    manifest: { inference: { chatTemplate: { type: 'llama3', enabled: true } } },
  }));
  assert.equal(llamaSession.supports('thinking'), false);
});

test('scoped completion preserves declared stopping reasons and raw token counts', async () => {
  for (const stopReason of ['max-tokens', 'eos-token', 'stop-token', 'stop-sequence', 'context-limit']) {
    const stats = { stopReason, prefillTokens: 4, tokensGenerated: 7 };
    const base = makeHandle();
    const evidence = await base.generateWithEvidence();
    const session = createScopedModelSession(makeHandle({
      inspect: null,
      advanced: { getStats: () => stats },
      generateWithEvidence: async () => ({ ...evidence, tokenIds: [1, 2, 3, 4, 5, 6, 7], stats }),
      async *generate() { yield ''; yield 'answer'; },
    }));
    const events = [];
    for await (const event of session.stream('prompt')) events.push(event);
    const expected = { schema: 'doppler.generation-completion/v1', stopReason,
      promptTokenCount: 4, generatedTokenCount: 7 };
    assert.deepEqual(events.at(-1).completion, expected);
    assert.deepEqual((await session.generate('prompt')).completion, expected);
    stats.tokensGenerated = 99;
    assert.equal(events.at(-1).completion.generatedTokenCount, 7);
  }
});

test('scoped stream never invents completion on failure or early consumer return', async () => {
  const events = [];
  const session = createScopedModelSession(makeHandle({ async *generate() { yield 'partial'; throw new Error('cancelled'); } }));
  await assert.rejects(async () => { for await (const event of session.stream('prompt')) events.push(event); }, /cancelled/);
  assert.deepEqual(events.map(event => event.type), ['text-delta']);
  const iterator = createScopedModelSession(makeHandle()).stream('prompt');
  assert.equal((await iterator.next()).value.type, 'text-delta');
  assert.equal((await iterator.return()).done, true);
});

test('scoped completion rejects invalid reasons or counters instead of inferring EOS', async () => {
  for (const stats of [{ stopReason: 'invented', prefillTokens: 1, tokensGenerated: 1 },
    { stopReason: 'max-tokens', prefillTokens: 1, tokensGenerated: -1 }]) {
    const session = createScopedModelSession(makeHandle({ advanced: { getStats: () => stats } }));
    await assert.rejects(async () => { for await (const _event of session.stream('prompt')) {} }, /stopping metadata/);
  }
});

test('specialized models reject generation and streaming capabilities', async () => {
  for (const flags of [{ supportsEmbedding: true }, { supportsSequence: true }]) {
    const session = createScopedModelSession(makeHandle(flags));
    assert.throws(() => session.require('generate'), /does not support/);
    assert.throws(() => session.require('stream'), /does not support/);
    await assert.rejects(session.generate('prompt'), /does not support/);
  }
});

test('unsupported observation policies fail closed on a generation session', async () => {
  const session = createScopedModelSession(makeHandle());
  await assert.rejects(
    session.generate('prompt', { observe: 'mystery-mode' }),
    /Unsupported Doppler observation policy/
  );
});

test('close is idempotent and blocks later work', async () => {
  const handle = makeHandle();
  const session = createScopedModelSession(handle);
  await session.close();
  await session.close();
  assert.equal(handle.unloadCount, 1);
  assert.equal(session.closed, true);
  await assert.rejects(session.generate('prompt'), /session is closed/);
});

test('concurrent close and disposal wait for the same unload', async () => {
  const unloading = Promise.withResolvers();
  let unloadCount = 0;
  const session = createScopedModelSession(makeHandle({
    async unload() {
      unloadCount += 1;
      await unloading.promise;
    },
  }));
  const first = session.close();
  const second = session.close();
  const disposal = session[Symbol.asyncDispose]();
  let secondFinished = false;
  second.then(() => { secondFinished = true; });
  try {
    await Promise.resolve();
    assert.equal(session.closed, true, 'closing immediately rejects new work');
    await assert.rejects(session.generate('prompt'), /session is closed/);
    assert.equal(secondFinished, false, 'close cannot report completion before resources are released');
  } finally {
    unloading.resolve();
    await Promise.all([first, second, disposal]);
  }
  assert.equal(unloadCount, 1);
});

test('every close caller observes the original unload failure without retrying cleanup', async () => {
  for (const synchronous of [false, true]) {
    const unloading = Promise.withResolvers();
    const failure = new Error('unload failed');
    let unloadCount = 0;
    const session = createScopedModelSession(makeHandle({
      unload() {
        unloadCount += 1;
        if (synchronous) throw failure;
        return unloading.promise;
      },
    }));
    const first = assert.rejects(session.close(), error => error === failure);
    const second = assert.rejects(session.close(), error => error === failure);
    const disposal = assert.rejects(session[Symbol.asyncDispose](), error => error === failure);
    if (!synchronous) unloading.reject(failure);
    await Promise.all([first, second, disposal]);
    await assert.rejects(session.close(), error => error === failure);
    assert.equal(unloadCount, 1);
  }
});

test('guided and deep inspection disclose non-representative execution', async () => {
  const session = createScopedModelSession(makeHandle());
  const guided = await session.inspect('prompt');
  assert.equal(guided.policy.id, 'demo/guided-quality');
  assert.equal(guided.policy.modifiesExecution, true);
  assert.ok(guided.quality);
  const deep = await session.inspect('prompt', {
    observationPolicy: 'deep-xray',
  });
  assert.equal(deep.policy.id, 'demo/deep-xray');
});

test('target scoring is capability-gated and returns the handle result unchanged', async () => {
  const result = Object.freeze({ schema: 'fixture.target-score', totalLogProb: -1.5 });
  const calls = [];
  const controller = new AbortController();
  const session = createScopedModelSession(makeHandle({
    async scoreTargetSequence(request, control) {
      calls.push({ request, control });
      return result;
    },
  }));
  assert.equal(session.supports('targetScoring'), true);
  assert.equal(session.require('targetScoring'), true);
  const request = { prompt: 'Q:', target: ' A', maxSeqLen: 64 };
  assert.equal(await session.scoreTargetSequence(request, { signal: controller.signal, extra: true }), result);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].request, request);
  assert.deepEqual(Object.keys(calls[0].control), ['signal']);
  assert.equal(calls[0].control.signal, controller.signal);
  await session.scoreTargetSequence(request);
  assert.equal(calls[1].control.signal, undefined);
});

test('target scoring rejects unsupported and specialized handles with a clear error', async () => {
  const unsupported = createScopedModelSession(makeHandle());
  assert.equal(unsupported.supports('targetScoring'), false);
  await assert.rejects(
    unsupported.scoreTargetSequence({ prompt: 'Q:', target: ' A', maxSeqLen: 64 }),
    /Doppler model "fixture-model" does not support "targetScoring"/
  );
  const embedding = createScopedModelSession(makeHandle({
    supportsEmbedding: true,
    async scoreTargetSequence() { throw new Error('must not run'); },
  }));
  assert.equal(embedding.supports('targetScoring'), false);
  const closed = createScopedModelSession(makeHandle({ async scoreTargetSequence() { return {}; } }));
  await closed.close();
  await assert.rejects(closed.scoreTargetSequence({}), /scoped session is closed/);
});

test('target scoring honors abort before and during the handle operation', async () => {
  let calls = 0;
  const session = createScopedModelSession(makeHandle({
    scoreTargetSequence(_request, { signal }) {
      calls += 1;
      return new Promise((_resolve, reject) => {
        signal.addEventListener('abort', () => reject(signal.reason), { once: true });
      });
    },
  }));
  const request = { prompt: 'Q:', target: ' A', maxSeqLen: 64 };
  const aborted = new AbortController();
  aborted.abort(new Error('caller cancelled'));
  await assert.rejects(session.scoreTargetSequence(request, { signal: aborted.signal }), /caller cancelled/);
  assert.equal(calls, 0);
  const controller = new AbortController();
  const pending = session.scoreTargetSequence(request, { signal: controller.signal });
  controller.abort(new Error('cancelled mid-score'));
  await assert.rejects(pending, /cancelled mid-score/);
  assert.equal(calls, 1);
});
