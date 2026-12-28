import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

// A model file states the number formats its kernels were compiled for, and a load refuses a runtime that states
// others. The configuration that every tier and platform extends must therefore state none.
const { runtime } = JSON.parse(readFileSync(new URL('../../src/config/runtime/default.json', import.meta.url), 'utf8'));
const stated = [];
(function walk(value, path) {
  for (const [key, item] of Object.entries(value)) {
    if (item && typeof item === 'object') walk(item, [...path, key]);
    else if (/^(activation|math|accum|output|kv)Dtype$/.test(key)) stated.push([...path, key].join('.'));
  }
})(runtime.inference, ['inference']);
assert.deepEqual(stated, []);
console.log('default-runtime-dtypes.test: ok');
