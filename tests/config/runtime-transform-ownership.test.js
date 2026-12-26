import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { dequantizeQ4KM } from '../../src/formats/q4k-dequant.js';
import { dequantizeQ4KM as converterDecoder } from '../../src/converter/quantizer.js';

assert.equal(converterDecoder, dequantizeQ4KM, 'the converter uses the one Q4_K_M decoder');
const policy = JSON.parse(await fs.readFile(new URL('../../tools/policies/source-architecture-policy.json', import.meta.url), 'utf8'));
assert.equal(policy.allowedDependencies.inference.includes('converter'), false);
assert.equal(policy.allowedDependencies.config.includes('converter'), false);
console.log('runtime-transform-ownership.test: one decoder and runtime boundaries passed');
