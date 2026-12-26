import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { TRANSFORMS } from '../../src/config/transforms/execution-graph-transforms.js';

// Only a rule can select a transform, so one that no rule names can never run.
const { capabilityTransforms } = JSON.parse(await readFile(
  new URL('../../src/rules/inference/capability-transforms.rules.json', import.meta.url), 'utf8'
));
const named = new Set(capabilityTransforms.flatMap((rule) => rule.transforms));
assert.deepEqual(Object.keys(TRANSFORMS).sort(), [...named].sort());
for (const name of ['remapQ4KDecodeToGemv', 'widenProjectionWeightsToF32', 'composeTransforms']) {
  assert.equal(TRANSFORMS[name], undefined, `${name} cannot be selected`);
}
console.log('capability-transform-registry.test: ok');
