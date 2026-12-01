import assert from 'node:assert/strict';
import test from 'node:test';

import { createDopplerProvider } from '../../src/client/provider.js';
import { AbortError } from '../../src/inference/pipelines/text/contracts/abort-contract.js';

const PROMPT = 'private prompt';
const fallback = { provider: 'openai', model: 'remote', baseUrl: 'https://fallback.invalid' };

// Records every network call; `respond` decides what the stubbed endpoint does with it.
async function withNetwork(respond, run) {
  const original = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url, init) => {
    calls.push({ url, init });
    return respond(init);
  };
  try {
    await run(calls);
  } finally {
    globalThis.fetch = original;
  }
}

const reply = () => new Response(JSON.stringify({ choices: [{ message: { content: 'remote text' } }] }));

function handleThat(generateText) {
  return {
    loaded: true, modelId: 'local', manifest: null, deviceInfo: null, generateText, async unload() {},
  };
}

function provider(generateText, config = {}) {
  return createDopplerProvider({ local: { handle: handleThat(generateText) }, fallback, ...config });
}

const cancellations = {
  'the signal reason': (controller) => { controller.abort(); throw controller.signal.reason; },
  'the pipeline AbortError': (controller) => { controller.abort(); throw new AbortError(); },
  'a custom reason': (controller) => { controller.abort(new Error('stopped by caller')); throw controller.signal.reason; },
  'an unrelated error after cancelling': (controller) => { controller.abort(); throw new Error('device lost'); },
  'an AbortError without a caller signal': () => { throw new AbortError(); },
};

for (const [name, cancel] of Object.entries(cancellations)) {
  for (const policy of [undefined, { mode: 'prefer-local' }, { mode: 'prefer-local', fallbackOn: ['unknown', 'gpu-device-lost'] }]) {
    test(`a cancelled local call never reaches the fallback: ${name}, policy ${JSON.stringify(policy)}`, async () => {
      await withNetwork(reply, async (calls) => {
        const controller = new AbortController();
        let thrown;
        const subject = provider(async () => {
          try { cancel(controller); } catch (error) { thrown = error; throw error; }
        }, policy ? { policy } : {});
        await assert.rejects(subject.generate({ prompt: PROMPT, signal: controller.signal }), (error) => error === thrown);
        assert.equal(calls.length, 0);
      });
    });
  }
}

test('an already cancelled call starts nothing, in every mode', async () => {
  for (const mode of ['local-only', 'prefer-local', 'prefer-cloud', 'cloud-only']) {
    await withNetwork(reply, async (calls) => {
      const controller = new AbortController();
      controller.abort();
      let started = 0;
      const subject = provider(async () => { started += 1; return 'local text'; }, { policy: { mode } });
      await assert.rejects(subject.generate({ prompt: PROMPT, signal: controller.signal }), { name: 'AbortError' });
      assert.deepEqual([calls.length, started], [0, 0], mode);
    });
  }
});

test('cancelling a cloud request aborts it and does not start local inference', async () => {
  const pending = ({ signal }) => new Promise((_, reject) => {
    signal.addEventListener('abort', () => reject(signal.reason), { once: true });
  });
  for (const mode of ['prefer-cloud', 'cloud-only']) {
    await withNetwork(pending, async (calls) => {
      const controller = new AbortController();
      let started = 0;
      const subject = provider(async () => { started += 1; return 'local text'; }, { policy: { mode } });
      const result = subject.generate({ prompt: PROMPT, signal: controller.signal });
      setImmediate(() => controller.abort());
      await assert.rejects(result, (error) => error === controller.signal.reason);
      assert.deepEqual([calls.length, started], [1, 0], mode);
    });
  }
});

test('a genuine local failure still falls back, carrying the live signal', async () => {
  await withNetwork(reply, async (calls) => {
    const controller = new AbortController();
    const subject = provider(async () => { throw new Error('device lost'); });
    const result = await subject.generate({ prompt: PROMPT, signal: controller.signal });
    assert.equal(result.inferenceSource, 'fallback');
    assert.equal(calls.length, 1);
    assert.equal(calls[0].init.signal, controller.signal);
  });
});

test('a local answer makes no network call', async () => {
  await withNetwork(reply, async (calls) => {
    const result = await provider(async () => 'local text').generate({ prompt: PROMPT });
    assert.equal(result.inferenceSource, 'local');
    assert.equal(calls.length, 0);
  });
});
