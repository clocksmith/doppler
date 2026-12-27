import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { createServeHandler, parseServeArgs } from '../../src/cli/doppler-serve.js';

const handler = createServeHandler();
const mockTextModel = {
  modelId: 'gemma-3-270m-it-q4k-ehf16-af32',
  sourceCheckpointId: 'google/gemma-3-270m-it',
  weightCapsuleId: 'gemma-3-270m-it-q4k-ehf16-af32-wp-catalog-v1',
  manifestVariantId: 'gemma-3-270m-it-q4k-ehf16-af32-mv-exec-v1',
  artifactCompleteness: 'complete',
  runtimePromotionState: 'manifest-owned',
  weightsRefAllowed: false,
  aliases: ['gemma3-270m'],
  modes: ['text', 'vision'],
  hf: {
    repoId: 'clocksmith/rdrr',
    revision: 'abc123',
    path: 'models/gemma-3-270m-it-q4k-ehf16-af32',
  },
};
const mockEmbeddingModel = {
  modelId: 'google-embeddinggemma-300m-q4k-ehf16-af32',
  sourceCheckpointId: 'google/embeddinggemma-300m',
  weightCapsuleId: 'google-embeddinggemma-300m-q4k-ehf16-af32-wp-catalog-v1',
  manifestVariantId: 'google-embeddinggemma-300m-q4k-ehf16-af32-mv-exec-v1',
  artifactCompleteness: 'complete',
  runtimePromotionState: 'manifest-owned',
  weightsRefAllowed: false,
  aliases: ['embeddinggemma-300m'],
  modes: ['embedding'],
  hf: {
    repoId: 'clocksmith/rdrr',
    revision: 'def456',
    path: 'models/google-embeddinggemma-300m-q4k-ehf16-af32',
  },
};
const mockResolution = {
  schema: 'doppler.resolution-identity/v1',
  logicalModelId: 'gemma3-270m',
  resolvedArtifactVariantId: `sha256:${'a'.repeat(64)}`,
  resolvedExecutionId: `sha256:${'b'.repeat(64)}`,
};

function createMockHandler(overrides = {}, loadedArtifact = null) {
  const calls = [];
  const mockHandler = createServeHandler({
    listModels: async () => [mockTextModel, mockEmbeddingModel],
    resolveModel: async (model) => {
      if (model === mockTextModel.modelId || mockTextModel.aliases.includes(model)) {
        return mockTextModel;
      }
      if (model === mockEmbeddingModel.modelId || mockEmbeddingModel.aliases.includes(model)) {
        return mockEmbeddingModel;
      }
      throw new Error(`Unknown quickstart model "${model}".`);
    },
    dopplerClient: {
      async chatText(messages, options) {
        calls.push({ kind: 'chatText', messages, options });
        return {
          content: 'Hello from Doppler.',
          usage: {
            promptTokens: 4,
            completionTokens: 3,
            totalTokens: 7,
          },
          evidence: {
            resolution: mockResolution,
            loadedArtifact,
          },
        };
      },
      async *chat(messages, options) {
        calls.push({ kind: 'chat', messages, options });
        yield 'Hello';
      },
    },
    ...overrides,
  });
  return { handler: mockHandler, calls };
}

function createFailingMockHandler(error) {
  const mockHandler = createServeHandler({
    listModels: async () => [mockTextModel],
    resolveModel: async (model) => {
      if (model === mockTextModel.modelId || mockTextModel.aliases.includes(model)) {
        return mockTextModel;
      }
      throw new Error(`Unknown quickstart model "${model}".`);
    },
    dopplerClient: {
      async chatText() {
        throw error;
      },
      async *chat() {
        throw error;
      },
    },
  });
  return mockHandler;
}

function createMockReq(method, url, body) {
  const bodyStr = body != null ? JSON.stringify(body) : '';
  const chunks = bodyStr ? [Buffer.from(bodyStr)] : [];
  let consumed = false;
  return {
    method,
    url,
    headers: { host: 'localhost:8080', 'content-type': 'application/json' },
    [Symbol.asyncIterator]() {
      return {
        next() {
          if (!consumed) {
            consumed = true;
            if (chunks.length > 0) {
              return Promise.resolve({ value: chunks[0], done: false });
            }
          }
          return Promise.resolve({ value: undefined, done: true });
        },
      };
    },
  };
}

function createMockRes() {
  const state = {
    statusCode: null,
    headers: {},
    chunks: [],
    ended: false,
    headersSent: false,
    destroyed: false,
  };
  return {
    state,
    writeHead(code, headers) {
      state.statusCode = code;
      state.headers = { ...state.headers, ...headers };
      state.headersSent = true;
    },
    write(chunk) {
      state.chunks.push(chunk);
    },
    end(body) {
      if (body) state.chunks.push(body);
      state.ended = true;
    },
    get headersSent() {
      return state.headersSent;
    },
    get destroyed() {
      return state.destroyed;
    },
  };
}

function parseBody(res) {
  return JSON.parse(res.state.chunks.join(''));
}

function sha256Hex(value) {
  return crypto.createHash('sha256').update(value).digest('hex');
}

function createLoadFailure() {
  const error = new Error(
    'Pipeline load phase "loadWeights" failed: Storage buffer size 805306368 exceeds device maxStorageBufferBindingSize (134217728).'
  );
  error.details = {
    pipelineLoadPhase: 'loadWeights',
    modelId: mockTextModel.modelId,
    weightLoadFailure: {
      tensorName: 'model.language_model.embed_tokens.weight',
      tensorRole: 'embedding',
      tensorDtype: 'F16',
      tensorShape: [262144, 1536],
      tensorSizeBytes: 805306368,
      tensorLoadStage: 'streamShardToGpuBuffer',
      toGPU: true,
      streamedUpload: true,
      deviceLimitFailure: {
        kind: 'gpu-resident-embedding-exceeds-device-limit',
        maxGpuResidentBytes: 134217728,
        maxStorageBufferBindingSize: 134217728,
        maxBufferSize: 134217728,
        maxStorageBuffersPerShaderStage: null,
        largeWeightMaxBytes: 107374182,
        embeddingKernel: {
          kernel: 'gather.wgsl',
          entry: 'main',
        },
        splitKernelExpected: false,
        activeSplitKernelMaxSections: null,
        maxSplitEmbeddingSections: 8,
        requiredSplitSections: 8,
      },
    },
  };
  return error;
}

// CLI args - model URL requires an explicit model identity
{
  assert.throws(
    () => parseServeArgs(['--model-url', 'models/local/gemma-4-e2b-it-q4k-ehf16-af32-int4ple']),
    /--model-url requires --model/
  );
}

// CLI args - local model path is normalized to file URL
{
  const localPath = 'models/local/gemma-4-e2b-it-q4k-ehf16-af32-int4ple';
  const settings = parseServeArgs(['--model', 'gemma4-e2b-int4ple', '--model-url', localPath]);
  assert.equal(settings.model, 'gemma4-e2b-int4ple');
  assert.equal(settings.modelUrl, pathToFileURL(path.resolve(localPath)).href);
}

// Health endpoint
{
  const req = createMockReq('GET', '/health');
  const res = createMockRes();
  await handler(req, res);
  assert.equal(res.state.statusCode, 200);
  const body = parseBody(res);
  assert.equal(body.status, 'ok');
  assert.equal(typeof body.version, 'string');
}

// Root serves health
{
  const req = createMockReq('GET', '/');
  const res = createMockRes();
  await handler(req, res);
  assert.equal(res.state.statusCode, 200);
  const body = parseBody(res);
  assert.equal(body.status, 'ok');
}

// Models endpoint
{
  const req = createMockReq('GET', '/v1/models');
  const res = createMockRes();
  await handler(req, res);
  assert.equal(res.state.statusCode, 200);
  const body = parseBody(res);
  assert.equal(body.object, 'list');
  assert.ok(Array.isArray(body.data));
  assert.ok(body.data.length >= 6, `Expected at least 6 text models, got ${body.data.length}`);
  const modelIds = body.data.map((m) => m.id);
  const expectedTextModelIds = [
    'gemma-3-270m-it-q4k-ehf16-af32',
    'gemma-4-e2b-it-q4k-ehf16-af32-int4ple',
    'qwen-3-5-0-8b-q4k-ehaf16',
    'qwen-3-5-2b-q4k-ehaf16',
  ];
  for (const modelId of expectedTextModelIds) {
    assert.ok(modelIds.includes(modelId), `${modelId} missing from text model list`);
  }
  for (const entry of body.data) {
    assert.equal(entry.object, 'model');
    assert.equal(entry.owned_by, 'doppler');
    assert.ok(entry.doppler);
    assert.equal(entry.doppler.artifactCompleteness, 'complete');
    assert.equal(entry.doppler.runtimePromotionState, 'manifest-owned');
    assert.equal(entry.doppler.weightsRefAllowed, false);
    assert.ok(entry.doppler.sourceCheckpointId);
    assert.ok(entry.doppler.weightCapsuleId);
    assert.ok(entry.doppler.manifestVariantId);
    assert.ok(entry.doppler.modes.includes('text'));
  }
}

// 404 for unknown endpoint
{
  const req = createMockReq('GET', '/v1/unknown');
  const res = createMockRes();
  await handler(req, res);
  assert.equal(res.state.statusCode, 404);
  const body = parseBody(res);
  assert.ok(body.error);
  assert.equal(body.error.type, 'not_found');
}

// Chat completions - missing body
{
  const req = createMockReq('POST', '/v1/chat/completions');
  const res = createMockRes();
  await handler(req, res);
  assert.equal(res.state.statusCode, 400);
  const body = parseBody(res);
  assert.ok(body.error);
}

// Chat completions - missing model
{
  const req = createMockReq('POST', '/v1/chat/completions', {
    messages: [{ role: 'user', content: 'hi' }],
  });
  const res = createMockRes();
  await handler(req, res);
  assert.equal(res.state.statusCode, 400);
  const body = parseBody(res);
  assert.ok(body.error.message.includes('model'));
}

// Chat completions - missing messages
{
  const req = createMockReq('POST', '/v1/chat/completions', {
    model: 'gemma3-270m',
  });
  const res = createMockRes();
  await handler(req, res);
  assert.equal(res.state.statusCode, 400);
  const body = parseBody(res);
  assert.ok(body.error.message.includes('messages'));
}

// Chat completions - invalid messages
{
  const req = createMockReq('POST', '/v1/chat/completions', {
    model: 'gemma3-270m',
    messages: [{ content: 'hi' }],
  });
  const res = createMockRes();
  await handler(req, res);
  assert.equal(res.state.statusCode, 400);
  const body = parseBody(res);
  assert.ok(body.error.message.includes('role'));
}

// Chat completions - unknown model fails before runtime load
{
  const req = createMockReq('POST', '/v1/chat/completions', {
    model: 'nonexistent-model',
    messages: [{ role: 'user', content: 'hi' }],
  });
  const res = createMockRes();
  await handler(req, res);
  assert.equal(res.state.statusCode, 400);
  const body = parseBody(res);
  assert.ok(body.error.message.includes('Unknown model'));
}

// Chat completions - embedding-only models are not exposed as chat models
{
  const req = createMockReq('POST', '/v1/chat/completions', {
    model: 'qwen-3-embedding-0-6b-q4k-ehf16-af32',
    messages: [{ role: 'user', content: 'hi' }],
  });
  const res = createMockRes();
  await handler(req, res);
  assert.equal(res.state.statusCode, 400);
  const body = parseBody(res);
  assert.ok(body.error.message.includes('not text-generative'));
}

// Chat completions - explicit runtime model source keeps response identity canonical
{
  const runtimeModel = { registryId: mockTextModel.modelId, url: 'file:///models/local/gemma-4-e2b-it-q4k-ehf16-af32-int4ple/' };
  const artifact = {
    modelId: 'gemma-4-e2b-it-q4k-ehf16-af32-int4ple',
    artifactVariantId: mockResolution.resolvedArtifactVariantId,
    sourceCheckpointId: 'local-checkpoint',
    weightCapsuleId: 'local-weights',
    manifestVariantId: 'local-variant',
  };
  const runtimeCalls = [];
  const mock = createMockHandler({
    resolveRuntimeModel(registryEntry, requestedModel) {
      runtimeCalls.push({ registryEntry, requestedModel });
      return runtimeModel;
    },
  }, artifact);
  const req = createMockReq('POST', '/v1/chat/completions', {
    model: 'gemma3-270m',
    messages: [{ role: 'user', content: 'hi' }],
    include_receipt: true,
  });
  const res = createMockRes();
  await mock.handler(req, res);
  assert.equal(res.state.statusCode, 200);
  assert.equal(runtimeCalls.length, 1);
  assert.equal(runtimeCalls[0].registryEntry.modelId, mockTextModel.modelId);
  assert.equal(runtimeCalls[0].requestedModel, 'gemma3-270m');
  assert.equal(mock.calls.length, 1);
  assert.deepEqual(mock.calls[0].options.model, {
    ...runtimeModel,
    logicalModelId: 'gemma3-270m',
  });
  const body = parseBody(res);
  assert.equal(body.model, mockTextModel.modelId);
  assert.equal(body.doppler_receipt.requestedModel, 'gemma3-270m');
  assert.equal(body.doppler_receipt.resolvedModel, artifact.modelId);
  assert.deepEqual(body.doppler_receipt.runtimeModelSource, {
    kind: 'url',
    url: runtimeModel.url,
  });
  assert.equal(body.doppler_receipt.catalogModelId, mockTextModel.modelId);
  assert.equal(body.doppler_receipt.artifact.source, 'loaded-manifest');
  assert.equal(body.doppler_receipt.artifact.manifestVariantId, artifact.manifestVariantId);
  assert.equal(body.doppler_receipt.artifact.hf, null);
}

// Chat completions - streaming uses explicit runtime model source too
{
  const runtimeModel = { url: 'file:///models/local/gemma-4-e2b-it-q4k-ehf16-af32-int4ple/' };
  const runtimeCalls = [];
  const mock = createMockHandler({
    resolveRuntimeModel(registryEntry, requestedModel) {
      runtimeCalls.push({ registryEntry, requestedModel });
      return runtimeModel;
    },
  });
  const req = createMockReq('POST', '/v1/chat/completions', {
    model: 'gemma3-270m',
    messages: [{ role: 'user', content: 'hi' }],
    stream: true,
  });
  const res = createMockRes();
  await mock.handler(req, res);
  assert.equal(res.state.statusCode, 200);
  assert.equal(runtimeCalls.length, 1);
  assert.equal(runtimeCalls[0].registryEntry.modelId, mockTextModel.modelId);
  assert.equal(runtimeCalls[0].requestedModel, 'gemma3-270m');
  assert.equal(mock.calls.length, 1);
  assert.deepEqual(mock.calls[0].options.model, {
    ...runtimeModel,
    logicalModelId: 'gemma3-270m',
  });
  const streamText = res.state.chunks.join('');
  assert.ok(streamText.includes(`"model":"${mockTextModel.modelId}"`));
  assert.ok(streamText.includes('data: [DONE]'));
}

// Chat completions - an answer cut at the token budget or the end of the context is "length"
for (const [stopReason, expected] of [['max-tokens', 'length'], ['context-limit', 'length'], ['stop-token', 'stop'], ['stop-sequence', 'stop'], [null, 'stop']]) {
  const mock = createMockHandler({
    dopplerClient: {
      async chatText() {
        return { content: 'Hello', usage: { promptTokens: 4, completionTokens: 3, totalTokens: 7 }, evidence: { stats: { stopReason } } };
      },
      async *chat(_messages, options) {
        yield 'Hello';
        if (stopReason) options.onStopReason(stopReason);
      },
    },
  });
  for (const stream of [false, true]) {
    const res = createMockRes();
    await mock.handler(createMockReq('POST', '/v1/chat/completions', {
      model: 'gemma3-270m', messages: [{ role: 'user', content: 'hi' }], stream,
    }), res);
    const reason = stream
      ? res.state.chunks.join('').match(/"finish_reason":"([a-z]+)"/)?.[1]
      : parseBody(res).choices[0].finish_reason;
    assert.equal(reason, expected, `${stopReason}, ${stream ? 'streamed' : 'whole'}`);
  }
}

// Chat completions - optional Doppler receipt
{
  const mock = createMockHandler();
  const req = createMockReq('POST', '/v1/chat/completions', {
    model: 'gemma3-270m',
    messages: [{ role: 'user', content: 'hi' }],
    max_tokens: 8,
    temperature: 0,
    top_k: 1,
    include_receipt: true,
  });
  const res = createMockRes();
  await mock.handler(req, res);
  assert.equal(res.state.statusCode, 200);
  assert.equal(mock.calls.length, 1);
  assert.deepEqual(mock.calls[0].options.model, {
    registryId: mockTextModel.modelId,
    logicalModelId: 'gemma3-270m',
  });
  assert.equal(mock.calls[0].options.maxTokens, 8);
  const body = parseBody(res);
  assert.equal(body.model, mockTextModel.modelId);
  assert.equal(body.choices[0].message.content, 'Hello from Doppler.');
  assert.equal(body.usage.total_tokens, 7);
  assert.equal(body.doppler_receipt.receiptVersion, 'doppler-serve-receipt-v2');
  assert.equal(body.doppler_receipt.schemaVersion, 2);
  assert.equal(body.doppler_receipt.surface, 'serve');
  assert.equal(body.doppler_receipt.endpoint, '/v1/chat/completions');
  assert.equal(body.doppler_receipt.status, 'pass');
  assert.equal(body.doppler_receipt.runtime, 'dopplerx');
  assert.equal(body.doppler_receipt.runtimePath, 'dopplerx.chatText');
  assert.deepEqual(body.doppler_receipt.runtimeModelSource, {
    kind: 'quickstart-registry',
    modelId: mockTextModel.modelId,
  });
  assert.equal(body.doppler_receipt.modelId, mockTextModel.modelId);
  assert.equal(body.doppler_receipt.requestedModel, 'gemma3-270m');
  assert.equal(body.doppler_receipt.resolvedModel, mockTextModel.modelId);
  assert.equal(body.doppler_receipt.resolutionStatus, 'resolved');
  assert.deepEqual(body.doppler_receipt.resolution, mockResolution);
  assert.equal(body.doppler_receipt.resolutionUnavailableReason, null);
  assert.equal(body.doppler_receipt.artifact.weightCapsuleId, mockTextModel.weightCapsuleId);
  assert.equal(body.doppler_receipt.artifact.hf.repoId, 'clocksmith/rdrr');
  assert.equal(body.doppler_receipt.request.messages.count, 1);
  assert.equal(body.doppler_receipt.request.messages.digest.algorithm, 'sha256');
  assert.match(body.doppler_receipt.request.messages.digest.value, /^[0-9a-f]{64}$/);
  assert.equal(body.doppler_receipt.request.messages.digest.bytes, 32);
  assert.equal(body.doppler_receipt.request.generationDigest.algorithm, 'sha256');
  assert.match(body.doppler_receipt.request.generationDigest.value, /^[0-9a-f]{64}$/);
  assert.equal(body.doppler_receipt.output.role, 'assistant');
  assert.equal(body.doppler_receipt.output.digest.value, sha256Hex('Hello from Doppler.'));
  assert.equal(body.doppler_receipt.output.digest.bytes, 19);
  assert.equal(body.doppler_receipt.output.textLength, 19);
  assert.equal(body.doppler_receipt.output.empty, false);
  assert.equal(body.doppler_receipt.transcript.digest.algorithm, 'sha256');
  assert.match(body.doppler_receipt.transcript.digest.value, /^[0-9a-f]{64}$/);
  assert.equal(body.doppler_receipt.generation.maxTokens, 8);
  assert.equal(body.doppler_receipt.generation.temperature, 0);
  assert.equal(body.doppler_receipt.generation.topK, 1);
  assert.deepEqual(body.doppler_receipt.usage, {
    promptTokens: 4,
    completionTokens: 3,
    totalTokens: 7,
  });
}

// Chat completions - failed receipt keeps runtime blocker attributable
{
  const failingHandler = createFailingMockHandler(createLoadFailure());
  const req = createMockReq('POST', '/v1/chat/completions', {
    model: 'gemma3-270m',
    messages: [{ role: 'user', content: 'hi' }],
    max_tokens: 8,
    temperature: 0,
    top_k: 1,
    include_receipt: true,
  });
  const res = createMockRes();
  await failingHandler(req, res);
  assert.equal(res.state.statusCode, 500);
  const body = parseBody(res);
  assert.ok(body.error.message.includes('loadWeights'));
  assert.equal(body.doppler_receipt.receiptVersion, 'doppler-serve-receipt-v2');
  assert.equal(body.doppler_receipt.surface, 'serve');
  assert.equal(body.doppler_receipt.status, 'diagnostic');
  assert.equal(body.doppler_receipt.resolutionStatus, 'unavailable');
  assert.equal(body.doppler_receipt.resolution, null);
  assert.equal(
    body.doppler_receipt.resolutionUnavailableReason,
    'execution-failed-before-resolution'
  );
  assert.equal(body.doppler_receipt.runtimePath, 'dopplerx.chatText');
  assert.equal(body.doppler_receipt.modelId, mockTextModel.modelId);
  assert.equal(body.doppler_receipt.request.messages.count, 1);
  assert.equal(body.doppler_receipt.request.messages.digest.algorithm, 'sha256');
  assert.match(body.doppler_receipt.request.messages.digest.value, /^[0-9a-f]{64}$/);
  assert.equal(body.doppler_receipt.generation.maxTokens, 8);
  assert.equal(body.doppler_receipt.failure.code, 'pipeline-load-failed');
  assert.equal(body.doppler_receipt.failure.stage, 'loadWeights');
  assert.equal(body.doppler_receipt.failure.modelId, mockTextModel.modelId);
  assert.equal(body.doppler_receipt.failure.weightLoadFailure.tensorRole, 'embedding');
  assert.equal(body.doppler_receipt.failure.weightLoadFailure.tensorSizeBytes, 805306368);
  assert.equal(
    body.doppler_receipt.failure.weightLoadFailure.deviceLimitFailure.kind,
    'gpu-resident-embedding-exceeds-device-limit'
  );
  assert.equal(
    body.doppler_receipt.failure.weightLoadFailure.deviceLimitFailure.maxGpuResidentBytes,
    134217728
  );
  assert.deepEqual(
    body.doppler_receipt.failure.weightLoadFailure.deviceLimitFailure.embeddingKernel,
    {
      kernel: 'gather.wgsl',
      entry: 'main',
    }
  );
}

// Chat completions - receipt is explicit and unavailable on stream responses
{
  const req = createMockReq('POST', '/v1/chat/completions', {
    model: 'gemma3-270m',
    messages: [{ role: 'user', content: 'hi' }],
    stream: true,
    include_receipt: true,
  });
  const res = createMockRes();
  await handler(req, res);
  assert.equal(res.state.statusCode, 400);
  const body = parseBody(res);
  assert.ok(body.error.message.includes('include_receipt'));
}

// Chat completions - receipt request aliases must agree
{
  const req = createMockReq('POST', '/v1/chat/completions', {
    model: 'gemma3-270m',
    messages: [{ role: 'user', content: 'hi' }],
    include_receipt: false,
    doppler_receipt: true,
  });
  const res = createMockRes();
  await handler(req, res);
  assert.equal(res.state.statusCode, 400);
  const body = parseBody(res);
  assert.ok(body.error.message.includes('must agree'));
}

// CORS preflight
{
  const req = createMockReq('OPTIONS', '/v1/chat/completions');
  const res = createMockRes();
  await handler(req, res);
  assert.equal(res.state.statusCode, 204);
  assert.equal(res.state.headers['Access-Control-Allow-Origin'], '*');
  assert.ok(res.state.headers['Access-Control-Allow-Methods'].includes('POST'));
}

// Malformed Host header returns 400 cleanly instead of rejecting unhandled
{
  const req = {
    method: 'GET',
    url: '/health',
    headers: { host: 'bad host name\n:999999' },
    async *[Symbol.asyncIterator]() {},
  };
  const res = createMockRes();
  await handler(req, res);
  assert.equal(res.state.statusCode, 400);
  const body = parseBody(res);
  assert.equal(body.error.type, 'invalid_request_error');
}

// Oversized request body returns 413 cleanly
{
  const req = {
    method: 'POST',
    url: '/v1/chat/completions',
    headers: { host: '127.0.0.1:8080' },
    async *[Symbol.asyncIterator]() {
      yield Buffer.alloc(9 * 1024 * 1024, 0x61);
    },
  };
  const res = createMockRes();
  await handler(req, res);
  assert.equal(res.state.statusCode, 413);
  const body = parseBody(res);
  assert.equal(body.error.type, 'request_too_large');
}

// Streaming mid-stream error terminates SSE cleanly instead of hanging
{
  const errorHandler = createMockHandler({
    dopplerClient: {
      async chatText() { return {}; },
      async *chat() {
        yield 'first ';
        throw new Error('boom mid-stream');
      },
    },
  }).handler;
  const req = createMockReq('POST', '/v1/chat/completions', {
    model: 'gemma3-270m',
    messages: [{ role: 'user', content: 'hi' }],
    stream: true,
  });
  const res = createMockRes();
  await errorHandler(req, res);
  assert.equal(res.state.statusCode, 200);
  assert.equal(res.state.ended, true);
  const streamText = res.state.chunks.join('');
  assert.ok(streamText.includes('first '));
  assert.ok(streamText.includes('boom mid-stream'));
  assert.ok(streamText.includes('data: [DONE]'));
}

// Pre-stream load failure returns JSON 500 without sending partial SSE headers
{
  const preFailHandler = createMockHandler({
    prefixCache: {
      policy: { enabled: true },
      getStats: () => ({}),
    },
    getCachedModel: async () => {
      throw new Error('load blew up before stream');
    },
    dopplerClient: {
      async chatText() { return {}; },
      async *chat() { yield 'never'; },
    },
  }).handler;
  const req = createMockReq('POST', '/v1/chat/completions', {
    model: 'gemma3-270m',
    messages: [{ role: 'user', content: 'hi' }],
    stream: true,
  });
  const res = createMockRes();
  await preFailHandler(req, res);
  assert.equal(res.state.statusCode, 500);
  const body = parseBody(res);
  assert.ok(body.error.message.includes('load blew up before stream'));
}

// A prompt that is too long is a 400, with a receipt too; any other failure before the first token is a 500,
// not a stream that opens and then reports it.
{
  const tooLong = Object.assign(new Error('internal advice'), { code: 'DOPPLER_PROMPT_TOO_LONG', promptTokens: 65, contextTokens: 64 });
  const ask = async (error, body) => {
    const { handler: failing } = createMockHandler({
      dopplerClient: {
        async chatText() { throw error; },
        async *chat() { throw error; },
      },
    });
    const res = createMockRes();
    await failing(createMockReq('POST', '/v1/chat/completions', {
      model: 'gemma3-270m', messages: [{ role: 'user', content: 'hi' }], ...body,
    }), res);
    return { status: res.state.statusCode, body: parseBody(res) };
  };
  for (const body of [{}, { stream: true }, { include_receipt: true }]) {
    const refused = await ask(tooLong, body);
    assert.equal(refused.status, 400);
    assert.equal(refused.body.error.type, 'invalid_request_error');
    assert.equal(refused.body.error.message, 'The prompt has 65 tokens and the context holds 64. Shorten the prompt.');
    assert.equal(refused.body.doppler_receipt !== undefined, body.include_receipt === true);
    const failed = await ask(new Error('device gone'), body);
    assert.equal(failed.status, 500);
    assert.equal(failed.body.error.type, 'server_error');
  }
}

// A stream opens when the prompt is admitted, however long the reading takes.
{
  let read;
  const reading = new Promise((resolve) => { read = resolve; });
  const { handler: slow } = createMockHandler({
    dopplerClient: {
      async chatText() { return {}; },
      async *chat(messages, options) {
        options.onPhase('preparing');
        await reading;
        options.onPhase('writing');
        yield 'late';
        options.onStopReason('eos-token');
      },
    },
  });
  const res = createMockRes();
  const answered = slow(createMockReq('POST', '/v1/chat/completions', {
    model: 'gemma3-270m', messages: [{ role: 'user', content: 'hi' }], stream: true,
  }), res);
  for (let i = 0; i < 100 && !res.state.headersSent; i += 1) await new Promise((resolve) => setImmediate(resolve));
  assert.equal(res.state.statusCode, 200, 'the headers wait for the prompt to be read');
  assert.equal(res.state.chunks.length, 1);
  assert.ok(res.state.chunks[0].includes('"role":"assistant"'));
  read();
  await answered;
  const text = res.state.chunks.join('');
  assert.equal(text.split('"role":"assistant"').length, 2, 'the stream opens once');
  assert.ok(text.includes('late') && text.endsWith('data: [DONE]\n\n'));
}

// A client that leaves while the prompt is read gets nothing, and the generation is told.
{
  let ended = false;
  let res;
  const { handler: leaving } = createMockHandler({
    dopplerClient: {
      async chatText() { return {}; },
      async *chat() {
        try {
          res.state.destroyed = true;
          yield 'late';
        } finally {
          ended = true;
        }
      },
    },
  });
  res = createMockRes();
  await leaving(createMockReq('POST', '/v1/chat/completions', {
    model: 'gemma3-270m', messages: [{ role: 'user', content: 'hi' }], stream: true,
  }), res);
  assert.equal(res.state.statusCode, null);
  assert.equal(ended, true);
}

console.log('doppler-serve-handler.test: ok');
