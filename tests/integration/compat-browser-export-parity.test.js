import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import test from 'node:test';

const manifest = JSON.parse(await fs.readFile(new URL('../../package.json', import.meta.url), 'utf8'));
const entry = async (condition) => import(new URL(`../../${manifest.exports['./compat'][condition]}`, import.meta.url));

test('./compat exports the same names to a browser as to Node', async () => {
  const [browser, node] = [await entry('browser'), await entry('import')];
  assert.deepEqual(Object.keys(browser).sort(), Object.keys(node).sort());
  for (const name of Object.keys(node)) assert.equal(typeof browser[name], typeof node[name], name);
});
