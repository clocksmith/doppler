import assert from 'node:assert/strict';

import { createModelHandle } from '../../src/client/model-host/model-session.js';
import { BundledTokenizer } from '../../src/inference/tokenizers/bundled.js';

function canonicalize(value) {
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map((entry) => canonicalize(entry)).join(',')}]`;
  return `{${Object.keys(value).sort().map((key) => (
    `${JSON.stringify(key)}:${canonicalize(value[key])}`
  )).join(',')}}`;
}

async function hashValue(value) {
  const digest = await crypto.subtle.digest(
    'SHA-256',
    new TextEncoder().encode(canonicalize(value))
  );
  const hex = Array.from(new Uint8Array(digest), (byte) => (
    byte.toString(16).padStart(2, '0')
  )).join('');
  return `sha256:${hex}`;
}

const runtimeConfig = {
  inference: {
    session: { speculation: null },
    generation: {
      maxTokens: 32,
      useSpeculative: false,
    },
    sampling: {
      temperature: 0.7,
      topP: 0.9,
      topK: 40,
      repetitionPenalty: 1.1,
      repetitionPenaltyWindow: 64,
      presencePenalty: 0,
      greedyThreshold: 0,
      suppressSpecialTokens: true,
      suppressSpecialLikeTokens: true,
      suppressTokenIds: [],
    },
    chatTemplate: {
      enabled: true,
    },
  },
};

const stats = {
  prefillTokens: 3,
  kernelPathId: 'qwen35-webgpu',
  kernelPathSource: 'execution-v1',
  executionPlan: {
    primary: {
      id: 'primary',
      kernelPathId: 'qwen35-webgpu',
      kernelPathSource: 'execution-v1',
      activationDtype: 'f16',
    },
    fallback: null,
    activePlanIdAtStart: 'primary',
    finalActivePlanId: 'primary',
    transitions: [],
  },
};

const pipeline = {
  revocationIdentity: Object.freeze({
    modelId: 'qwen-test',
    manifestVariantId: 'observed-test-variant',
    artifactVariantId: `sha256:${'a'.repeat(64)}`,
  }),
  modelConfig: {
    chatTemplateEnabled: true,
  },
  manifest: {
    inference: {
      chatTemplate: {
        enabled: true,
      },
    },
  },
  runtimeConfig,
  resolvedRuntimeSession: {
    id: `sha256:${'b'.repeat(64)}`,
  },
  isLoaded: true,
  tokenizer: {
    encode() {
      return [11, 12, 13];
    },
    decode(tokenIds) {
      return tokenIds.map((tokenId) => `[${tokenId}]`).join('');
    },
  },
  async generateTokenIds(prompt, options) {
    if (prompt === 'hello') {
      assert.deepEqual(options, {
        ...runtimeConfig.inference.sampling,
        stopSequences: [],
        useSpeculative: false,
        speculation: null,
        seed: undefined,
        maxTokens: 4,
        temperature: 0,
        topK: 1,
        topP: 1,
        useChatTemplate: false,
      });
    } else {
      assert.deepEqual(prompt, [{ role: 'user', content: 'hello' }]);
      assert.deepEqual(options, {
        ...runtimeConfig.inference.sampling, maxTokens: 2,
        stopSequences: [], useSpeculative: false, speculation: null, useChatTemplate: true, seed: undefined,
      });
    }
    return {
      tokenIds: [101, 202],
      stats,
    };
  },
  getKernelCapabilities() {
    return {
      adapterInfo: {
        vendor: 'test-vendor',
        architecture: 'test-architecture',
        device: 'test-device',
        description: 'test adapter',
      },
      hasF16: true,
      hasSubgroups: false,
      maxBufferSize: 4096,
      deviceEpoch: 3,
    };
  },
  generate() {},
  async embed(prompt) {
    assert.equal(prompt, 'embedding input');
    return {
      embedding: new Float32Array([0.25, 0.75]),
      tokens: [31, 32],
      seqLen: 2,
      embeddingMode: 'mean',
      phase: null,
    };
  },
  embedBatch() {},
  embedImage() {},
  embedAudio() {},
  transcribeImage() {},
  transcribeAudio() {},
  transcribeVideo() {},
  unload() {},
};

const handle = createModelHandle(pipeline, {
  logicalModelId: 'qwen-logical',
  modelId: 'qwen-test',
  manifestHash: 'a'.repeat(64),
});
assert.equal(handle.generationContextMinimumBytes, null);
pipeline.kvCache = { getMemoryStats: () => ({ allocated: 201326592 }) };
assert.equal(handle.generationContextMinimumBytes, 201326592);
delete pipeline.kvCache;
const evidence = await handle.generateWithEvidence('hello', {
  maxTokens: 4,
  temperature: 0,
  topK: 1,
  topP: 1,
  useChatTemplate: false,
});

assert.equal(evidence.schema, 'doppler_generation_evidence/v1');
assert.equal(handle.logicalModelId, 'qwen-logical');
assert.equal(handle.resolvedArtifactVariantId, `sha256:${'a'.repeat(64)}`);
assert.equal(evidence.outputText, '[101][202]');
assert.deepEqual(evidence.tokenIds, [101, 202]);
assert.equal(evidence.generationConfig.maxTokens, 4);
assert.equal(evidence.generationConfig.temperature, 0);
assert.equal(evidence.generationConfig.topK, 1);
assert.equal(evidence.generationConfig.topP, 1);
assert.equal(evidence.generationConfig.repetitionPenalty, 1.1);
assert.equal(evidence.generationConfig.presencePenalty, 0);
assert.equal(evidence.generationConfig.useChatTemplate, false);
assert.equal(
  evidence.generationConfigHash,
  await hashValue(evidence.generationConfig)
);
assert.equal(
  evidence.transcriptHash,
  await hashValue(evidence.transcript)
);
assert.equal(evidence.backendIdentity.backend, 'webgpu');
assert.equal(evidence.backendIdentity.kernelPathId, 'qwen35-webgpu');
assert.equal(evidence.backendIdentity.executionPlanId, 'primary');
assert.equal(evidence.backendIdentity.activationDtype, 'f16');
assert.equal(
  evidence.backendIdentityHash,
  await hashValue(evidence.backendIdentity)
);
assert.equal(
  evidence.runtimeProfileHash,
  await hashValue(evidence.runtimeProfile)
);
assert.equal(evidence.resolution.schema, 'doppler.resolution-identity/v1');
assert.equal(evidence.resolution.logicalModelId, 'qwen-logical');
assert.equal(evidence.resolution.resolvedArtifactVariantId, `sha256:${'a'.repeat(64)}`);
assert.equal(evidence.resolution.resolvedExecutionId, await hashValue(evidence.executionIdentity));
assert.equal(
  evidence.executionIdentity.resolvedRuntimeSessionId,
  `sha256:${'b'.repeat(64)}`
);
assert.equal(evidence.loadedArtifact.modelId, 'qwen-test');
assert.equal(evidence.loadedArtifact.manifestVariantId, 'observed-test-variant');
assert.equal(evidence.loadedArtifact.artifactVariantId, evidence.resolution.resolvedArtifactVariantId);
assert.equal(evidence.runtimeProfile.model.modelId, 'qwen-test');
assert.equal(evidence.runtimeProfile.model.manifestHash, `sha256:${'a'.repeat(64)}`);
assert.equal(
  evidence.runtimeProfile.resolvedRuntimeSessionId,
  `sha256:${'b'.repeat(64)}`
);

runtimeConfig.inference.sampling.presencePenalty = 0.75;
const penaltyEvidence = await handle.generateWithEvidence('hello', {
  maxTokens: 4, temperature: 0, topK: 1, topP: 1, useChatTemplate: false,
});
assert.equal(penaltyEvidence.generationConfig.presencePenalty, 0.75);
assert.notEqual(penaltyEvidence.generationConfigHash, evidence.generationConfigHash);
assert.deepEqual(penaltyEvidence.tokenIds, evidence.tokenIds);
runtimeConfig.inference.sampling.presencePenalty = 0;

const adapterDigest = `sha256:${'c'.repeat(64)}`;
pipeline.getActiveLoRA = () => ({
  name: 'same-name-adapter',
  identity: {
    schema: 'doppler.lora-execution-identity/v1',
    id: 'adapter-v1',
    name: 'same-name-adapter',
    tensorCount: 2,
    digest: adapterDigest,
  },
});
const adapterEvidence = await handle.generateWithEvidence('hello', {
  maxTokens: 4,
  temperature: 0,
  topK: 1,
  topP: 1,
  useChatTemplate: false,
});
assert.equal(adapterEvidence.executionIdentity.activeAdapter, 'same-name-adapter');
assert.equal(adapterEvidence.executionIdentity.activeAdapterId, 'adapter-v1');
assert.equal(adapterEvidence.executionIdentity.activeAdapterDigest, adapterDigest);
assert.notEqual(adapterEvidence.resolution.resolvedExecutionId, evidence.resolution.resolvedExecutionId);

const originalGenerateTokenIds = pipeline.generateTokenIds;
let changingAdapter = pipeline.getActiveLoRA();
pipeline.getActiveLoRA = () => changingAdapter;
pipeline.generateTokenIds = async (...args) => {
  const result = await originalGenerateTokenIds(...args);
  changingAdapter = {
    ...changingAdapter,
    identity: {
      ...changingAdapter.identity,
      digest: `sha256:${'d'.repeat(64)}`,
    },
  };
  return result;
};
await assert.rejects(
  () => handle.generateWithEvidence('hello', {
    maxTokens: 4,
    temperature: 0,
    topK: 1,
    topP: 1,
    useChatTemplate: false,
  }),
  /adapter changed during Doppler execution/
);
pipeline.generateTokenIds = originalGenerateTokenIds;

pipeline.getActiveLoRA = () => ({ name: 'unidentified-adapter' });
await assert.rejects(
  () => handle.generateWithEvidence('hello', { maxTokens: 1 }),
  /lacks exact tensor identity/
);
pipeline.getActiveLoRA = () => null;

const chatResponse = await handle.chatText([
  { role: 'user', content: 'hello' },
], { maxTokens: 2 });
assert.equal(chatResponse.content, '[101][202]');
assert.deepEqual(chatResponse.usage, {
  promptTokens: 3,
  completionTokens: 2,
  totalTokens: 5,
});
assert.equal(chatResponse.evidence.resolution.logicalModelId, 'qwen-logical');

const embeddingEvidence = await handle.embedWithEvidence('embedding input');
assert.equal(embeddingEvidence.schema, 'doppler_embedding_evidence/v1');
assert.deepEqual(Array.from(embeddingEvidence.embedding), [0.25, 0.75]);
assert.equal(embeddingEvidence.resolution.logicalModelId, 'qwen-logical');
assert.equal(
  embeddingEvidence.resolution.resolvedExecutionId,
  await hashValue(embeddingEvidence.executionIdentity)
);
assert.equal(embeddingEvidence.executionIdentity.activeAdapter, null);
assert.equal(
  embeddingEvidence.inputHash,
  await hashValue({ text: 'embedding input' })
);
assert.equal(
  embeddingEvidence.outputHash,
  await hashValue({
    embedding: [0.25, 0.75],
    tokens: [31, 32],
    seqLen: 2,
    embeddingMode: 'mean',
  })
);

delete pipeline.runtimeConfig.inference.chatTemplate;
pipeline.generateTokenIds = async (_prompt, options) => ({
  tokenIds: [303],
  stats,
});
const modelDefaultEvidence = await handle.generateWithEvidence('hello', {
  maxTokens: 1,
});
assert.equal(modelDefaultEvidence.generationConfig.useChatTemplate, true);

delete pipeline.modelConfig.chatTemplateEnabled;
const disabledDefaultEvidence = await handle.generateWithEvidence('hello', {
  maxTokens: 1,
});
assert.equal(disabledDefaultEvidence.generationConfig.useChatTemplate, false);

const missingExecutionIdentityHandle = createModelHandle({
  ...pipeline,
  resolvedRuntimeSession: null,
}, {
  logicalModelId: 'qwen-logical',
  modelId: 'qwen-test',
  manifestHash: 'a'.repeat(64),
});
await assert.rejects(
  () => missingExecutionIdentityHandle.generateWithEvidence('hello', { maxTokens: 1 }),
  /requires resolvedRuntimeSessionId as a SHA-256 digest/
);

console.log('doppler-generation-evidence.test: ok');

let constrainedCalls = 0;
const constrainedHandle = createModelHandle({ ...pipeline,
  async generateTokenIds() { constrainedCalls += 1; return { tokenIds: [101], stats }; },
}, { logicalModelId: 'constraint-test', modelId: 'constraint-test', manifestHash: 'a'.repeat(64) });
const constraint = { id: 'json-object-syntax-v1', contentDigest: `sha256:${'d'.repeat(64)}` };
await assert.rejects(constrainedHandle.generateWithEvidence('x', { logitMaskFn() {} }), /logitMaskIdentity/);
await assert.rejects(constrainedHandle.generateWithEvidence('x', { logitMaskIdentity: constraint }), /executed/);
await assert.rejects(constrainedHandle.generateWithEvidence('x', { logitMaskFn() {}, logitMaskIdentity: { ...constraint, contentDigest: 'forged' } }), /SHA-256/);
assert.equal(constrainedCalls, 0);
const masked = await constrainedHandle.generateWithEvidence('x', { logitMaskFn() {}, logitMaskIdentity: constraint });
assert.deepEqual(masked.generationConfig.logitMaskIdentity, constraint);
const different = await constrainedHandle.generateWithEvidence('x', { logitMaskFn() {}, logitMaskIdentity: { ...constraint, contentDigest: `sha256:${'e'.repeat(64)}` } });
assert.notEqual(masked.generationConfigHash, different.generationConfigHash);
constraint.contentDigest = `sha256:${'f'.repeat(64)}`;
assert.equal(masked.generationConfig.logitMaskIdentity.contentDigest, `sha256:${'d'.repeat(64)}`);
console.log('doppler-generation-evidence constraints: ok');

// Inspection events arrive before completion without changing sampling/batching.
let releaseStream;
let emitToken;
let observedOptions;
let streamCalls = 0;
let streamStarted = Promise.withResolvers();
const streamHandle = createModelHandle({
  ...pipeline,
  manifest: { ...pipeline.manifest, tokenizer: { type: 'test', digest: 'fixture' } },
  async generateTokenIds(_prompt, options) {
    streamCalls++;
    observedOptions = options;
    emitToken = options.onToken;
    options.onToken?.(101, '');
    await new Promise((resolve) => { releaseStream = resolve; streamStarted.resolve(); });
    options.onToken?.(202, '');
    return { tokenIds: [101, 202], stats };
  },
}, { modelId: 'stream-test', manifestHash: 'a'.repeat(64) });

await assert.rejects(streamHandle.inspect.generate('test', { onEvent: 'bad' }), /onEvent must be a function/);
await assert.rejects(streamHandle.inspect.generate('test', { generation: { onToken() {} } }), /inspection owns/);
assert.equal(streamCalls, 0);
const events = [];
const streamedResult = streamHandle.inspect.generate('test', { onEvent: (event) => events.push(event) });
await streamStarted.promise;
assert.deepEqual(events, [{ type: 'token', tokenId: 101, index: 0 }]);
assert.equal(observedOptions.disableCommandBatching, undefined);
assert.equal(observedOptions.profile, undefined);
assert.equal(observedOptions.onLogits, undefined);
releaseStream();
const streamedReceipt = await streamedResult;
assert.deepEqual(events.slice(0, 2), [
  { type: 'token', tokenId: 101, index: 0 },
  { type: 'token', tokenId: 202, index: 1 },
]);
assert.equal(events.at(-1).type, 'inspection-complete');
assert.equal(events.at(-1).receipt, streamedReceipt);
emitToken(999, '');
assert.equal(events.length, 3, 'Events after completion are ignored');
streamStarted = Promise.withResolvers();
const unstreamedResult = streamHandle.inspect.generate('test');
await streamStarted.promise;
releaseStream();
const unstreamedReceipt = await unstreamedResult;
assert.deepEqual(streamedReceipt.generationEvidence, unstreamedReceipt.generationEvidence);
assert.deepEqual(streamedReceipt.fingerprint, unstreamedReceipt.fingerprint);

const abortedEvents = [];
const streamController = new AbortController();
streamStarted = Promise.withResolvers();
const abortedResult = streamHandle.inspect.generate('test', {
  generation: { signal: streamController.signal },
  onEvent: (event) => abortedEvents.push(event),
});
await streamStarted.promise;
streamController.abort();
emitToken(999, '');
releaseStream();
await assert.rejects(abortedResult, { name: 'AbortError' });
assert.deepEqual(abortedEvents, [{ type: 'token', tokenId: 101, index: 0 }]);
await assert.rejects(streamHandle.inspect.generate('test', {
  onEvent() { throw new Error('Observer failure'); },
}), /Observer failure/);
assert.doesNotThrow(() => emitToken(999, ''), 'Failed runs close their event stream');
console.log('doppler-generation-evidence inspection streaming: ok');

// Probability-capturing policies attach the matching token record to the live
// event so evidence UIs do not have to wait for the completed receipt.
{
  const probabilityHandle = createModelHandle({
    ...pipeline,
    manifest: { ...pipeline.manifest, tokenizer: { type: 'test', digest: 'fixture' } },
    async generateTokenIds(_prompt, options) {
      const logits = new Float32Array([0, 3, 1]);
      options.onLogits?.(logits, { tokenId: 1, inputTokenCount: 0 });
      options.onToken?.(1, '[1]');
      return { tokenIds: [1], stats };
    },
  }, { modelId: 'probability-stream-test', manifestHash: 'a'.repeat(64) });
  const probabilityEvents = [];
  const receipt = await probabilityHandle.inspect.generate('test', {
    policyId: 'demo/guided-quality',
    onEvent: (event) => probabilityEvents.push(event),
  });
  assert.equal(probabilityEvents[0].type, 'token');
  assert.equal(probabilityEvents[0].token.text, '[1]');
  assert.equal(probabilityEvents[0].token.index, 0);
  assert.equal(probabilityEvents[0].token.tokenId, 1);
  assert.ok(probabilityEvents[0].token.probability > 0.8);
  assert.deepEqual(probabilityEvents[0].token, receipt.tokens[0]);
}
console.log('doppler-generation-evidence probability streaming: ok');

// Branch replay: explicit inputTokenIds reach the pipeline as exact inputIds,
// receipts record what was prefilled, and a pipeline that does not prefill the
// requested IDs fails closed instead of silently tokenizing the prompt.
{
  let executed;
  const tokenizer = { type: 'test', digest: 'fixture' };
  const replayHandle = createModelHandle({
    ...pipeline,
    manifest: { ...pipeline.manifest, tokenizer },
    async generateTokenIds(_prompt, options) {
      executed = options;
      options.onLogits?.(new Float32Array([0, 3, 1]), { tokenId: 1, inputTokenCount: 0 });
      options.onToken?.(1, '[1]');
      return { tokenIds: [1], inputTokenIds: options.inputIds ? [...options.inputIds] : [9, 8], stats };
    },
  }, { modelId: 'replay-test', manifestHash: 'a'.repeat(64) });
  const plain = await replayHandle.inspect.generate('test', { policyId: 'demo/guided-quality' });
  assert.deepEqual(plain.inputTokenIds, [9, 8]);
  assert.equal(executed.inputIds, undefined, 'A text prompt keeps prompt tokenization');
  const branched = await replayHandle.inspect.generate('test', {
    policyId: 'demo/guided-quality',
    inputTokenIds: [9, 8, 1, 2],
  });
  assert.deepEqual(executed.inputIds, [9, 8, 1, 2]);
  assert.deepEqual(branched.inputTokenIds, [9, 8, 1, 2]);
  assert.deepEqual(branched.fingerprint.identity.promptTokenIds, [9, 8, 1, 2]);
  assert.equal(branched.tokens.length, branched.generatedTokenIds.length);
  await assert.rejects(replayHandle.inspect.generate('test', { inputTokenIds: [] }), /non-empty array/);
  await assert.rejects(replayHandle.inspect.generate('test', { inputTokenIds: [1, -2] }), /inputTokenIds\[1\]/);
  await assert.rejects(replayHandle.inspect.generate('test', { generation: { inputIds: [1] } }), /options\.inputTokenIds/);
  const unreported = createModelHandle({
    ...pipeline,
    manifest: { ...pipeline.manifest, tokenizer },
    async generateTokenIds() { return { tokenIds: [1], stats }; },
  }, { modelId: 'replay-unreported', manifestHash: 'a'.repeat(64) });
  await assert.rejects(unreported.inspect.generate('test', { inputTokenIds: [3] }),
    /did not prefill the requested inputTokenIds exactly/);
  assert.equal((await unreported.inspect.generate('test')).inputTokenIds, null);
}
console.log('doppler-generation-evidence exact-prefix replay: ok');

{
  let executed;
  const model = createModelHandle({
    ...pipeline,
    async generateTokenIds(_prompt, options) {
      executed = options;
      assert.equal(Object.isFrozen(options), true);
      assert.equal(Object.isFrozen(options.suppressTokenIds), true);
      return { tokenIds: [101], stats };
    },
  }, { modelId: 'request-parity', manifestHash: 'a'.repeat(64) });
  const zero = await model.generateWithEvidence('request', { presencePenalty: 0 });
  const changed = await model.generateWithEvidence('request', { presencePenalty: 0.75 });
  assert.equal(executed.presencePenalty, 0.75);
  for (const key of Object.keys(runtimeConfig.inference.sampling)) {
    assert.deepEqual(changed.generationConfig[key], executed[key], `evidence records executed ${key}`);
  }
  assert.notEqual(zero.generationConfigHash, changed.generationConfigHash);
}

// Structured inspection carries the entire conversation into the pipeline and
// fingerprints the exact templated prefix, including when a branch follows it.
{
  const messages = [{ role: 'user', content: 'Remember cobalt.' },
    { role: 'assistant', content: 'Remembered.' }, { role: 'user', content: 'What color?' }];
  const encoded = text => Array.from(new TextEncoder().encode(text));
  const literal = '<start_of_turn>user\nRemember cobalt.<end_of_turn>\n'
    + '<start_of_turn>model\nRemembered.<end_of_turn>\n'
    + '<start_of_turn>user\nWhat color?<end_of_turn>\n<start_of_turn>model\n';
  let executedPrompt, executedIds, calls = 0;
  const chatPipeline = {
    ...pipeline,
    modelConfig: { ...pipeline.modelConfig, chatTemplateType: 'gemma' },
    manifest: { ...pipeline.manifest, tokenizer: { type: 'fixture' }, inference: { chatTemplate: { enabled: true, type: 'gemma' } } },
    tokenizer: { encode: encoded, decode: ids => ids.map(id => `[${id}]`).join('') },
    async generateTokenIds(prompt, options) {
      calls++;executedPrompt = structuredClone(prompt);
      executedIds = options.inputIds ? [...options.inputIds] : encoded(literal);
      return { tokenIds: [1], inputTokenIds: executedIds, stats };
    },
  };
  const chat = createModelHandle(chatPipeline, { modelId: 'chat-inspection', manifestHash: 'a'.repeat(64) });
  const first = await chat.inspect.generate({ messages }, { generation: { useChatTemplate: true } });
  assert.deepEqual(executedPrompt, { messages });
  assert.deepEqual(first.inputTokenIds, encoded(literal));
  assert.deepEqual(first.fingerprint.identity.promptTokenIds, encoded(literal));
  const branchPrefix = [...first.inputTokenIds, 1, 2];
  const fork = await chat.inspect.generate({ messages }, { inputTokenIds: branchPrefix });
  assert.deepEqual(executedIds, branchPrefix);
  assert.deepEqual(fork.fingerprint.identity.promptTokenIds, branchPrefix);
  for (const invalid of ['', '  ', 4, null, {}, { messages: [] }, { messages: 'bad' }, []]) {
    await assert.rejects(chat.inspect.generate(invalid), /non-empty text or chat messages/);
  }
  await assert.rejects(chat.inspect.generate({ messages: [{ role: 'unknown', content: 'bad' }] }), /role/);
  assert.equal(calls, 2, 'Malformed chat must fail before pipeline execution');
  // Usage counts the prompt that ran, whatever the options made of the messages.
  const counted = createModelHandle({ ...chatPipeline, async generateTokenIds(_prompt, options) {
    return { tokenIds: [1], inputTokenIds: options.useChatTemplate ? [5, 6, 7, 8] : [5, 6], stats: { ...stats, prefillTokens: 99 } };
  } }, { modelId: 'chat-usage', manifestHash: 'a'.repeat(64) });
  assert.equal((await counted.chatText(messages, { useChatTemplate: true })).usage.promptTokens, 4);
  assert.equal((await counted.chatText(messages, { useChatTemplate: false })).usage.promptTokens, 2);
  const legacy = createModelHandle({ ...chatPipeline, async generateTokenIds() { return { tokenIds: [1], stats }; } },
    { modelId: 'legacy-chat-inspection', manifestHash: 'a'.repeat(64) });
  const fallback = await legacy.inspect.generate({ messages }, { generation: { useChatTemplate: true } });
  assert.equal(fallback.inputTokenIds, null);
  assert.deepEqual(fallback.fingerprint.identity.promptTokenIds, encoded(literal), 'Legacy pipelines use the existing templating helper when input IDs are unavailable');
  const changed = { messages: messages.map((m, i) => i === 0 ? { ...m, content: 'Remember crimson.' } : m) };
  const other = await legacy.inspect.generate(changed, { generation: { useChatTemplate: true } });
  assert.notEqual(other.fingerprint.fullDigest, fallback.fingerprint.fullDigest, 'Different earlier turns cannot share a comparison fingerprint');
}

// Layer projection: recorded vectors go through the pipeline's own projection,
// and the result says it is a projection, not generated tokens.
{
  let seen = null;
  const projecting = createModelHandle({
    ...pipeline,
    async projectHiddenStates(hiddenStates, rowCount) {
      seen = { values: Array.from(hiddenStates), rowCount };
      // Two rows over a three-token vocabulary.
      return { logits: new Float32Array([0, 3, 1, 2, 0, 0]), rowCount, vocabSize: 3 };
    },
  }, { modelId: 'projection-test', manifestHash: 'a'.repeat(64) });
  const first = new Float32Array([1, 2]);
  const vectors = [first, new Float32Array([3, 4])];
  const pending = projecting.inspect.projectLayerOutputs({ vectors, topK: 2 });
  first[0] = 99; // The caller's vector is snapshotted before the pipeline runs.
  vectors.pop(); // The row count belongs to the same snapshot as the values.
  const projection = await pending;
  assert.deepEqual(seen, { values: [1, 2, 3, 4], rowCount: 2 });
  assert.equal(projection.schema, 'doppler.layer-projection/v1');
  assert.deepEqual(projection.projection, { through: ['final-normalization', 'output-head'], kind: 'projected' });
  assert.deepEqual(projection.rows.map((row) => row.candidates.map((candidate) => candidate.tokenId)), [[1, 2], [0, 1]]);
  const total = Math.exp(0) + Math.exp(3) + Math.exp(1);
  assert.ok(Math.abs(projection.rows[0].candidates[0].probability - Math.exp(3) / total) < 1e-12, 'Probabilities are over the whole vocabulary row');
  await assert.rejects(projecting.inspect.projectLayerOutputs({ vectors: [], topK: 2 }), /1 to 64 vectors/);
  await assert.rejects(projecting.inspect.projectLayerOutputs({ vectors: [first], topK: 0 }), /topK as a whole number from 1 to 64/);
  await assert.rejects(projecting.inspect.projectLayerOutputs({ vectors: [first, new Float32Array(3)], topK: 1 }), /vectors of one length/);
  await assert.rejects(projecting.inspect.projectLayerOutputs({ vectors: [[1, 2]], topK: 1 }), /Float32Array/);
  await assert.rejects(handle.inspect.projectLayerOutputs({ vectors: [first], topK: 1 }), /cannot project hidden states/);
}

// Incremental token text and phase delivery through generateWithEvidence (used
// when adapters/loRAs execute through session.generate instead of session.stream).
{
  const streamTokenizer = new BundledTokenizer({
    vocabSize: 0,
    deferSpecialTokens: true,
    addBosToken: false,
    addEosToken: false,
  });
  const markers = ['<think>', '</think>', '<eos>'];
  streamTokenizer.load({
    model: {
      type: 'BPE',
      vocab: {
        ...Object.fromEntries(Array.from({ length: 256 }, (_, i) => [`<0x${i.toString(16).padStart(2, '0')}>`, i])),
        ...Object.fromEntries(markers.map((text, i) => [text, 256 + i])),
      },
      merges: [],
      byte_fallback: true,
    },
    pre_tokenizer: { type: 'ByteLevel', add_prefix_space: false },
    added_tokens: markers.map((content, i) => ({ id: 256 + i, content, special: true })),
  });
  const encodeBytes = (text) => [...new TextEncoder().encode(text)];
  const streamStats = { ...stats, stopReason: 'stop-token' };

  // 1. Plain tokenizer with split multi-byte UTF-8 streams cleanly with no U+FFFD.
  {
    const plainIds = [...encodeBytes('Cost: €12'), 258];
    const tokenEvents = [];
    const phases = [];
    const streamingHandle = createModelHandle({
      ...pipeline,
      modelConfig: { ...pipeline.modelConfig, stopTokenIds: [258] },
      tokenizer: streamTokenizer,
      getStats: () => streamStats,
      async generateTokenIds(_prompt, options) {
        options._onPrefillStart?.();
        options._onPromptTokenIds?.(encodeBytes('hi'));
        for (const tokenId of plainIds) {
          options.onToken?.(tokenId, '');
        }
        return { inputTokenIds: encodeBytes('hi'), tokenIds: plainIds, stats: streamStats };
      },
    }, { modelId: 'qwen-test', manifestHash: 'a'.repeat(64) });
    const evidence = await streamingHandle.generateWithEvidence('hi', {
      useChatTemplate: false,
      onToken: (tokenId, delta) => tokenEvents.push({ tokenId, delta }),
      onPhase: (phase) => phases.push(phase),
    });
    assert.equal(evidence.outputText, 'Cost: €12');
    assert.deepEqual(phases, ['preparing', 'writing']);
    assert.equal(tokenEvents.map((event) => event.delta).join(''), 'Cost: €12');
    assert.equal(tokenEvents.some((event) => event.delta.includes('\ufffd')), false);
  }

  // 2. Inkling 2 protocol suppresses thinking text and streams visible writing deltas.
  {
    const inklingMarkers = {
      200001: '<|message_model|>',
      200004: '<|content_text|>',
      200006: '<|content_model_end_sampling|>',
      200008: '<|content_thinking|>',
      200010: '<|end_message|>',
    };
    const inklingTokenizer = {
      encode: (text) => streamTokenizer.encode(text),
      decode: (ids) => (ids.length === 1 && inklingMarkers[ids[0]] ? inklingMarkers[ids[0]] : streamTokenizer.decode(ids, true, false)),
      createIncrementalDecoder: () => streamTokenizer.createIncrementalDecoder(),
    };
    const inklingIds = [200001, 200008, ...encodeBytes('hidden'), 200010, 200001, 200004, ...encodeBytes('19 €'), 200010, 200006];
    const tokenEvents = [];
    const phases = [];
    const inklingHandle = createModelHandle({
      ...pipeline,
      modelConfig: { ...pipeline.modelConfig, chatTemplateType: 'inkling2', stopTokenIds: [200006] },
      tokenizer: inklingTokenizer,
      getStats: () => streamStats,
      async generateTokenIds(_prompt, options) {
        options._onPrefillStart?.();
        options._onPromptTokenIds?.(encodeBytes('prompt'));
        for (const tokenId of inklingIds) {
          options.onToken?.(tokenId, '');
        }
        return { inputTokenIds: encodeBytes('prompt'), tokenIds: inklingIds, stats: streamStats };
      },
    }, { modelId: 'inkling-test', manifestHash: 'a'.repeat(64) });
    const evidence = await inklingHandle.generateWithEvidence('prompt', {
      useChatTemplate: true,
      onToken: (tokenId, delta) => tokenEvents.push({ tokenId, delta }),
      onPhase: (phase) => phases.push(phase),
    });
    assert.equal(evidence.outputText, '19 €');
    assert.deepEqual(phases, ['preparing', 'thinking', 'writing']);
    assert.equal(tokenEvents.map((event) => event.delta).join(''), '19 €');
    assert.equal(tokenEvents.some((event) => event.delta.includes('hidden')), false);
  }

  // 3. Reasoning model with prompt-opened <think> uses _onPromptTokenIds for phases & deltas.
  {
    const reasoningContract = {
      schema: 'doppler.reasoning-output/v1',
      openingToken: { id: 256, text: '<think>' },
      closingToken: { id: 257, text: '</think>' },
    };
    const promptWithOpenThink = [...encodeBytes('<|im_start|>assistant\n'), 256, ...encodeBytes('\n')];
    const generatedIds = [...encodeBytes('secret thought'), 257, ...encodeBytes('Visible €'), 258];
    const tokenEvents = [];
    const phases = [];
    const reasoningHandle = createModelHandle({
      ...pipeline,
      modelConfig: { ...pipeline.modelConfig, reasoningOutput: reasoningContract, stopTokenIds: [258] },
      tokenizer: streamTokenizer,
      getStats: () => streamStats,
      async generateTokenIds(_prompt, options) {
        options._onPrefillStart?.();
        options._onPromptTokenIds?.(promptWithOpenThink);
        for (const tokenId of generatedIds) {
          options.onToken?.(tokenId, '');
        }
        return { inputTokenIds: promptWithOpenThink, tokenIds: generatedIds, stats: streamStats };
      },
    }, { modelId: 'reasoning-test', manifestHash: 'a'.repeat(64) });
    const evidence = await reasoningHandle.generateWithEvidence('prompt', {
      useChatTemplate: false,
      onToken: (tokenId, delta) => tokenEvents.push({ tokenId, delta }),
      onPhase: (phase) => phases.push(phase),
    });
    assert.equal(evidence.outputText, 'Visible €');
    assert.deepEqual(phases, ['preparing', 'thinking', 'writing']);
    assert.equal(tokenEvents.map((event) => event.delta).join(''), 'Visible €');
    assert.equal(tokenEvents.some((event) => event.delta.includes('secret')), false);
  }
}
