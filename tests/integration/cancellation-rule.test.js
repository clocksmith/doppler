// A cancelled operation never starts a fallback, a retry or a recorded failure, whichever
// way the caller cancelled it. No device is opened: every network and transport is a stub.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { pathToFileURL } from 'node:url';

import { fetchManifestPayloadFromBaseUrl } from '../../src/client/runtime/model-source.js';
import { resetRuntimeConfig, setRuntimeConfig } from '../../src/config/runtime.js';
import * as errors from '../../src/errors/doppler-error.js';
import { createRemoteTensorSource } from '../../src/experimental/browser/tensor-source-download.js';
import { downloadShard } from '../../src/experimental/distribution/shard-delivery.js';
import * as abortContract from '../../src/inference/pipelines/text/contracts/abort-contract.js';
import { ShardCache } from '../../src/loader/shard-cache.js';
import { fetchWithRetry } from '../../src/storage/download/retry.js';

const { AbortError } = abortContract;
const { isCancellation, waitUnlessAborted } = errors;
const deadline = () => new DOMException('The operation was aborted due to timeout', 'TimeoutError');

// Each entry is how a caller can stop an operation.
const REASONS = {
  'abort()': () => undefined,
  'a custom error': () => new Error('network unavailable: user left'),
  'a string': () => 'user left',
  'a deadline': deadline,
  'an error with a retryable message': () => new Error('HTTP 503: shard manifest timeout'),
};

async function withFetch(stub, run) {
  const original = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url, init) => { calls.push(url); return stub(init, calls.length); };
  try {
    return await run(calls);
  } finally {
    globalThis.fetch = original;
  }
}

async function rejection(promise) {
  return promise.then(() => assert.fail('must reject'), (error) => error);
}

test('one predicate decides what a cancellation is', () => {
  assert.equal(abortContract.isCancellation, isCancellation);
  assert.equal(abortContract.isAbortError, errors.isAbortError);
  const aborted = AbortSignal.abort();
  const active = new AbortController().signal;
  for (const error of [new AbortError(), new DOMException('x', 'AbortError'), errors.createAbortError(), { code: 'ABORT_ERR' }]) {
    assert.equal(isCancellation(error), true);
    assert.equal(isCancellation(error, active), true);
  }
  for (const error of [new Error('device lost'), deadline(), undefined, null, 'user left', { code: 'COMMAND_DEVICE_LOST' }]) {
    assert.equal(isCancellation(error), false);
    assert.equal(isCancellation(error, active), false, 'a deeper deadline is a failure');
    assert.equal(isCancellation(error, aborted), true);
  }
});

test('no other module tests for AbortError by name', () => {
  // Host picker dialogs report dismissal this way; tooling may not depend on the errors owner.
  const allowed = new Set([
    'src/errors/doppler-error.js', 'src/tooling/command-envelope.js',
    'src/experimental/browser/browser-converter.js', 'src/experimental/browser/file-picker.js',
  ]);
  const found = fs.readdirSync('src', { recursive: true }).map((file) => `src/${file.split(path.sep).join('/')}`)
    .filter((file) => file.endsWith('.js') && /name\s*[!=]==\s*['"]AbortError/u.test(fs.readFileSync(file, 'utf8')));
  assert.deepEqual(found.filter((file) => !allowed.has(file)), []);
});

test('a retry delay ends at cancellation and leaves no listener behind', async () => {
  const controller = new AbortController();
  const wait = waitUnlessAborted(60_000, controller.signal);
  controller.abort(new Error('stop'));
  assert.equal(await rejection(wait), controller.signal.reason);
  assert.equal(await rejection(waitUnlessAborted(60_000, controller.signal)), controller.signal.reason);
  let listeners = 0;
  await waitUnlessAborted(0, /** @type {AbortSignal} */ (/** @type {unknown} */ ({
    aborted: false, addEventListener: () => { listeners += 1; }, removeEventListener: () => { listeners -= 1; },
  })));
  assert.equal(listeners, 0);
});

for (const [name, reason] of Object.entries(REASONS)) {
  test(`an asset request is not retried: ${name}`, async () => {
    setRuntimeConfig({ loading: { distribution: { maxRetries: 3, initialRetryDelayMs: 1, maxRetryDelayMs: 1 } } });
    try {
      const controller = new AbortController();
      await withFetch(() => { controller.abort(reason()); throw controller.signal.reason; }, async (calls) => {
        assert.equal(await rejection(fetchWithRetry('https://example.test/a', { signal: controller.signal })),
          controller.signal.reason);
        assert.equal(calls.length, 1);
      });
      const late = new AbortController();
      setRuntimeConfig({ loading: { distribution: { maxRetries: 3, initialRetryDelayMs: 60_000, maxRetryDelayMs: 60_000 } } });
      await withFetch(() => { setImmediate(() => late.abort(reason())); throw new TypeError('fetch failed'); }, async (calls) => {
        assert.equal(await rejection(fetchWithRetry('https://example.test/a', { signal: late.signal })), late.signal.reason);
        assert.equal(calls.length, 1);
      });
    } finally {
      resetRuntimeConfig();
    }
  });

  test(`an HTTP shard is not retried: ${name}`, async () => {
    const controller = new AbortController();
    await withFetch(() => { controller.abort(reason()); throw controller.signal.reason; }, async (calls) => {
      const error = await rejection(shard(controller.signal, { sourceOrder: ['http'], maxRetries: 3 }));
      assert.equal(isCancellation(error, controller.signal), true);
      assert.equal(calls.length, 1);
    });
    const late = new AbortController();
    await withFetch(() => { setImmediate(() => late.abort(reason())); throw new TypeError('fetch failed'); }, async (calls) => {
      await rejection(shard(late.signal, { sourceOrder: ['http'], maxRetries: 3, initialRetryDelayMs: 60_000, maxRetryDelayMs: 60_000 }));
      assert.equal(calls.length, 1);
    });
  });

  test(`a cancelled peer transfer is not retried and does not reach HTTP: ${name}`, async () => {
    const controller = new AbortController();
    let transfers = 0;
    const transport = async () => {
      transfers += 1;
      controller.abort(reason());
      throw controller.signal.reason;
    };
    await withFetch(() => new Response(new Uint8Array(4)), async (calls) => {
      const error = await rejection(shard(controller.signal, {
        sourceOrder: ['p2p', 'http'], maxRetries: 0,
        p2p: { enabled: true, timeoutMs: 1000, maxRetries: 3, retryDelayMs: 1, transport },
      }));
      assert.equal(error.name, 'AbortError');
      // The caller is released at once; the transfer itself must also have stopped.
      await waitUnlessAborted(30);
      assert.deepEqual([transfers, calls.length], [1, 0]);
    });
  });

  test(`a cancelled range probe does not start a whole-file download: ${name}`, async () => {
    const controller = new AbortController();
    await withFetch(() => { controller.abort(reason()); throw controller.signal.reason; }, async (calls) => {
      const error = await rejection(createRemoteTensorSource('https://example.test/m.gguf', {
        signal: controller.signal, allowDownloadFallback: true,
      }));
      assert.equal(error, controller.signal.reason);
      assert.equal(calls.length, 1);
    });
  });
}

test('an ordinary failure is still retried and still falls back', async () => {
  setRuntimeConfig({ loading: { distribution: { maxRetries: 2, initialRetryDelayMs: 1, maxRetryDelayMs: 1 } } });
  try {
    await withFetch((init, call) => { if (call < 3) throw new TypeError('fetch failed'); return new Response('ok'); }, async (calls) => {
      assert.equal((await fetchWithRetry('https://example.test/a', { signal: new AbortController().signal })).status, 200);
      assert.equal(calls.length, 3);
    });
  } finally {
    resetRuntimeConfig();
  }
  let transfers = 0;
  const failing = async () => { transfers += 1; throw deadline(); };
  await withFetch(() => new Response(new Uint8Array([1, 2, 3, 4])), async (calls) => {
    const result = await shard(new AbortController().signal, {
      sourceOrder: ['p2p', 'http'], maxRetries: 0,
      p2p: { enabled: true, timeoutMs: 1000, maxRetries: 2, retryDelayMs: 1, transport: failing },
    });
    assert.equal(result.source, 'http');
    assert.deepEqual([transfers, calls.length], [3, 1], 'a peer deadline is retried, then HTTP serves the shard');
  });
});

test('reading a local manifest keeps the cancellation instead of wrapping it', async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'doppler-cancel-'));
  try {
    const file = path.join(root, 'manifest.json');
    fs.writeFileSync(file, '{}');
    const error = await rejection(fetchManifestPayloadFromBaseUrl('', AbortSignal.abort(), pathToFileURL(file).href));
    assert.equal(error.name, 'AbortError');
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test('an interrupted shard stream resumes by range, a cancelled one does not', async () => {
  for (const [failure, expected] of [[new Error('socket dropped'), 1], [new AbortError(), 0]]) {
    let ranges = 0;
    const cache = new ShardCache({
      maxEntries: 0, verifyHashes: false,
      customRangeLoader: async (_index, start, length) => { ranges += 1; return new Uint8Array([1, 2, 3, 4]).slice(start, start + length).buffer; },
      customStreamLoader: async function* stream() { yield new Uint8Array([1, 2]); throw failure; },
    });
    const read = (async () => { for await (const chunk of cache.streamRange(0, 0, 4, { chunkBytes: 4 })) void chunk; })();
    if (expected) await read;
    else assert.equal(await rejection(read), failure);
    assert.equal(ranges, expected);
  }
});

function shard(signal, distributionConfig) {
  return downloadShard('https://example.test/models', 0, { filename: 'shard_0.bin', size: 4 }, {
    signal, algorithm: 'sha256', writeToStore: false, distributionConfig,
    expectedManifestVersionSet: 'manifest:v1:sha256:abc123',
    expectedHash: '9f64a747e1b97f131fabb6b447296c9b6f0201e79fb3c5356e6c77e89b6a806a',
    maxRetries: distributionConfig.maxRetries,
    initialRetryDelayMs: distributionConfig.initialRetryDelayMs ?? 1,
    maxRetryDelayMs: distributionConfig.maxRetryDelayMs ?? 1,
  });
}
