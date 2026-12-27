import assert from 'node:assert/strict';

import { parseCliArguments } from '../../src/cli/argument-contract.js';
import { normalizeModelUrl, performIntake, readJsonObjectInput } from '../../src/cli/commands/bundle.js';
import { buildRequest } from '../../src/cli/doppler-cli.js';
import { isAbsoluteUrl } from '../../src/formats/absolute-url.js';
import { loadRuntimeConfigFromRef } from '../../src/tooling/browser-harness/runtime-config.js';

// A Windows drive letter parses as a protocol. These paths must reach the file system, never fetch().
const PATHS = ['C:\\no such folder\\a.json', 'c:/no-such-folder/a.json', '\\\\server\\share\\a.json', 'no-such-folder/a.json'];
const ADDRESSES = ['https://example.test/a.json', 'file:///C:/no-such-folder/a.json'];

for (const value of PATHS) assert.equal(isAbsoluteUrl(value), false, value);
for (const value of [...ADDRESSES, 'data:application/json,{}', 'HTTP://example.test/']) assert.equal(isAbsoluteUrl(value), true, value);

const originalFetch = globalThis.fetch;
let fetched = [];
globalThis.fetch = async (url) => {
  fetched.push(String(url));
  return new Response(JSON.stringify({ request: { workload: 'inference', modelId: 'm' }, runtime: { shared: {} } }));
};
try {
  // --config and --convert-config
  for (const value of PATHS) {
    await assert.rejects(readJsonObjectInput(value, '--config'), /--config not found or unreadable/, value);
    const intake = await performIntake({ convertConfigValue: value });
    assert.match(JSON.stringify(intake), /--convert-config not found or unreadable/, value);
  }
  assert.deepEqual(fetched, []);
  for (const value of ADDRESSES) await readJsonObjectInput(value, '--config');
  assert.deepEqual(fetched, ADDRESSES);
  assert.deepEqual(await readJsonObjectInput('{"a":1}', '--config'), { a: 1 });

  // --runtime-config
  const request = async (flag, value) => (await buildRequest(parseCliArguments([
    'verify', '--config', '{"request":{"workload":"inference","modelId":"m"}}', flag, value,
  ]))).request;
  for (const value of PATHS) {
    assert.match((await request('--runtime-config', value)).runtimeConfigUrl, /^file:\/\//, value);
  }
  for (const value of ADDRESSES) {
    assert.equal((await request('--runtime-config', value)).runtimeConfigUrl, value);
  }
  assert.deepEqual((await request('--runtime-config', '{"shared":{}}')).runtimeConfig, { shared: {} });

  // --runtime-profile names a profile, so it refuses every kind of path.
  for (const value of PATHS.slice(0, 3)) {
    await assert.rejects(request('--runtime-profile', value), /not a file path/, value);
  }

  // request.modelUrl inside --config
  assert.equal(normalizeModelUrl('C:\\my models\\qwen\\'), 'file:///C:/my%20models/qwen');
  assert.equal(normalizeModelUrl('https://example.test/qwen'), 'https://example.test/qwen');

  // A profile's "extends" and a request's configChain
  fetched = [];
  await loadRuntimeConfigFromRef('C:\\my files\\base#1.json', {});
  await loadRuntimeConfigFromRef('c:/files/base', {});
  assert.deepEqual(fetched, ['file:///C:/my%20files/base%231.json', 'file:///c:/files/base.json']);
} finally {
  globalThis.fetch = originalFetch;
}

console.log('cli-windows-paths.test: ok');
