import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { writeTinyWindowedModel } from '../helpers/tiny-windowed-model.js';
import { getDevice, destroyDevice } from '../../src/gpu/device.js';

// At the end of its cache an answer stops with a reason and keeps its tokens; a prompt that does not
// fit is refused before anything reaches the GPU. With and without a sliding window.
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  console.log(`context-limit-gpu: skipped (${probe.reason})`);
  process.exit(0);
}
const { createPipeline } = await import('../../src/inference/pipelines/text.js');
const { createScopedModelSession } = await import('../../src/client/runtime/scoped-session.js');
const { createNodeFileArtifactStorageContext } = await import('../../src/storage/artifact-storage-context.js');
const { createModelHandle } = await import('../../src/client/model-host/model-session.js');
const { createServeHandler } = await import('../../src/cli/doppler-serve.js');
const HOLDS = 64;
const ids = Array.from({ length: 128 }, (_, i) => 3 + ((i * 17 + (i >> 2)) % 60));

// doppler-serve over HTTP with the real client handle. Only the tokenizer is a stand-in: the tiny
// vocabulary cannot encode a chat, so every chat becomes `length` tokens.
async function withServer(pipeline, manifest, run) {
  const handle = createModelHandle(pipeline, { modelId: manifest.modelId, manifestHash: `sha256:${'a'.repeat(64)}` });
  const { tokenizer } = pipeline;
  const { encode } = tokenizer;
  const generation = { suppressTokenIds: [0, 1], useChatTemplate: false };
  const server = http.createServer(createServeHandler({
    resolveModel: async () => ({ modelId: manifest.modelId, modes: ['text'] }),
    dopplerClient: {
      chat: (messages, { model, ...options }) => handle.chat(messages, { ...options, ...generation }),
      chatText: (messages, { model, ...options }) => handle.chatText(messages, { ...options, ...generation }),
    },
  }));
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const ask = async (length, body) => {
    pipeline.resetGenerationState();
    tokenizer.encode = () => ids.slice(0, length);
    const response = await fetch(`http://127.0.0.1:${server.address().port}/v1/chat/completions`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: manifest.modelId, messages: [{ role: 'user', content: 'hello' }], temperature: 0, ...body }),
    });
    return { status: response.status, text: await response.text() };
  };
  try {
    await run(ask);
  } finally {
    tokenizer.encode = encode;
    await new Promise((resolve) => { server.close(resolve); server.closeAllConnections(); });
  }
}

for (const slidingWindow of [16, null]) {
  const files = await writeTinyWindowedModel({ slidingWindow, maxSeqLen: 128 });
  const manifest = JSON.parse(await fs.readFile(path.join(files.directory, 'manifest.json'), 'utf8'));
  // The random model may choose its end token; here only the budget and the cache end an answer.
  manifest.eos_token_id = 0;
  const open = (maxSeqLen) => createPipeline(manifest, {
    runtimeConfig: { inference: { session: { kvcache: { maxSeqLen } } } },
    storage: createNodeFileArtifactStorageContext(pathToFileURL(files.directory).href, manifest),
  });
  const answer = async (pipeline, length, maxTokens, more = {}) => {
    pipeline.resetGenerationState();
    const tokens = [];
    for await (const token of pipeline.generateTokens('', {
      inputIds: ids.slice(0, length), useChatTemplate: false, maxTokens, temperature: 0, suppressTokenIds: [0, 1], ...more,
    })) tokens.push(token);
    return { tokens, reason: pipeline.getStats().stopReason };
  };
  const label = `window ${slidingWindow}`;
  let chose = false;
  const whole = await open(128);
  const short = await open(HOLDS);
  const { stopTokenIds } = short.modelConfig;
  try {
    // The last token is sampled and not read, so an answer has one token more than fits behind the prompt.
    for (const length of [HOLDS - 9, HOLDS - 1, HOLDS]) {
      const room = HOLDS - length + 1;
      const cut = await answer(short, length, 40);
      assert.equal(cut.reason, 'context-limit', `${label}, ${length} tokens`);
      assert.deepEqual(cut.tokens, (await answer(whole, length, 40)).tokens.slice(0, room), `${label}, ${length} tokens`);
      assert.equal(cut.tokens.length, room);
      assert.equal(short.getStats().prefillTokens, length);
      assert.equal(short.getStats().tokensGenerated, room);

      // On a tie the full context is the reason, because the caller cannot continue; with room left it is
      // the budget.
      assert.deepEqual(await answer(short, length, room), cut);
      if (room > 1) assert.equal((await answer(short, length, room - 1)).reason, 'max-tokens');
    }
    // An end the model chose, on the very last place, comes before both limits.
    // Greedy answers of this model repeat a token, so these are drawn, with a seed.
    for (let seed = 1; seed <= 20 && !chose; seed += 1) {
      const more = { temperature: 4, topK: 0, topP: 1, seed };
      const cut = await answer(short, HOLDS - 2, 40, more);
      const last = cut.tokens.at(-1);
      if (cut.tokens.indexOf(last) < 2) continue;
      chose = true;
      const text = short.tokenizer.decode([last]);
      for (const maxTokens of [3, 40]) {
        assert.deepEqual(await answer(short, HOLDS - 2, maxTokens, { ...more, stopSequences: [text] }), { tokens: cut.tokens, reason: 'stop-sequence' });
        short.modelConfig.stopTokenIds = [...stopTokenIds, last];
        try {
          assert.deepEqual(await answer(short, HOLDS - 2, maxTokens, more), { tokens: cut.tokens, reason: 'stop-token' });
        } finally {
          short.modelConfig.stopTokenIds = stopTokenIds;
        }
      }
    }
    assert.ok(chose, 'no answer of three tokens ended with a new one');

    const session = createScopedModelSession({
      modelId: manifest.modelId, manifest, loaded: true,
      generate: (_prompt, options) => short.generate('', options),
      advanced: { getStats: () => short.getStats() },
    });
    const { queue } = getDevice();
    const submit = queue.submit;
    let submissions = 0;
    queue.submit = function (...args) { submissions += 1; return submit.apply(this, args); };
    try {
      await assert.rejects(answer(short, HOLDS + 1, 4), /has 65 tokens and this session holds 64\. The model allows 128: set runtimeConfig/);
      await assert.rejects(answer(whole, 128, 4, { inputIds: [...ids, 5] }), /has 129 tokens and this session holds 128\.$/);
      const early = [];
      await assert.rejects(async () => {
        for await (const event of session.stream('prompt', { inputIds: ids.slice(0, HOLDS + 1), useChatTemplate: false, maxTokens: 4 })) early.push(event.type);
      }, /has 65 tokens and this session holds 64/);
      assert.deepEqual(early, [], 'no phase is reported for a prompt that is refused');
      assert.equal(submissions, 0, `${label}: a refused prompt reached the GPU`);
      const admitted = [];
      short.resetGenerationState();
      for await (const text of short.generate('', { inputIds: ids.slice(0, 20), useChatTemplate: false, maxTokens: 2,
        suppressTokenIds: [0, 1], onPhase: (phase) => admitted.push([phase, submissions]) })) assert.ok(text);
      assert.deepEqual(admitted[0], ['preparing', 0], 'a prompt that fits is reported before the GPU reads it');
    } finally {
      queue.submit = submit;
    }
    assert.equal((await answer(short, 20, 4)).tokens.length, 4, 'the session answers again after a refusal');

    // The public session accepts the reason and keeps the text.
    let reason = null;
    short.resetGenerationState();
    const events = [];
    for await (const event of session.stream('prompt', { inputIds: ids.slice(0, HOLDS - 4), useChatTemplate: false, maxTokens: 40,
      temperature: 0, suppressTokenIds: [0, 1], onStopReason: (value) => { reason = value; } })) events.push(event);
    assert.equal(reason, 'context-limit');
    assert.deepEqual(events.at(-1).completion,
      { schema: 'doppler.generation-completion/v1', stopReason: 'context-limit', promptTokenCount: HOLDS - 4, generatedTokenCount: 5 });
    assert.ok(events.at(-1).outputText.length > 0);

    // Both limits are "length" in the server's answer, through the real chat() and chatText().
    await withServer(short, manifest, async (ask) => {
      for (const max_tokens of [40, 2]) {
        const whole = await ask(HOLDS - 4, { max_tokens });
        assert.equal(whole.status, 200, whole.text);
        assert.equal(JSON.parse(whole.text).choices[0].finish_reason, 'length');
        assert.equal(JSON.parse(whole.text).usage.completion_tokens, Math.min(max_tokens, 5));
        const streamed = await ask(HOLDS - 4, { max_tokens, stream: true });
        const chunks = streamed.text.split('\n\n').filter((line) => line.startsWith('data: {')).map((line) => JSON.parse(line.slice(6)));
        assert.equal(chunks.at(-1).choices?.[0].finish_reason, 'length', streamed.text);
        assert.equal(chunks.map((chunk) => chunk.choices[0].delta.content ?? '').join(''), JSON.parse(whole.text).choices[0].message.content);
      }
      // A prompt that does not fit is the caller's fault, in both forms.
      for (const stream of [false, true]) {
        const refused = await ask(HOLDS + 1, { max_tokens: 4, stream });
        assert.equal(refused.status, 400, refused.text);
        const { message, type } = JSON.parse(refused.text).error;
        assert.equal(type, 'invalid_request_error');
        assert.equal(message, 'The prompt has 65 tokens and the context holds 64. Shorten the prompt.');
      }
    });
  } finally {
    await short.unload();
    await whole.unload();
    await files.remove();
  }
}
console.log('context-limit-gpu: ok');
destroyDevice();
