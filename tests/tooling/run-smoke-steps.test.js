import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { smokeSteps, WORKFLOW } from '../../tools/run-smoke-steps.js';

const workflow = `
      - run: npm ci --ignore-scripts
      - name: Several lines
        run: |
          echo one
      - name: Named
        run: npm run named:check
      - run: npm ci --prefix tools/part --ignore-scripts
      - run: npm test --prefix tools/part
`;
assert.deepEqual(smokeSteps(workflow), {
  steps: ['npm run named:check', 'npm test --prefix tools/part'],
  onlyInCi: ['npm ci --ignore-scripts', 'a step of several lines', 'npm ci --prefix tools/part --ignore-scripts'],
});
assert.deepEqual(smokeSteps(workflow, () => false).steps,
  ['npm run named:check', 'npm ci --prefix tools/part --ignore-scripts', 'npm test --prefix tools/part'],
  'A part with its own packages is installed when it has none.');
assert.throws(() => smokeSteps('jobs: {}'), /has no steps to run/);

// Nothing in the real workflow is lost: every "run:" is a step here or named as only in CI.
const source = readFileSync(WORKFLOW, 'utf8');
const { steps, onlyInCi } = smokeSteps(source);
assert.equal(steps.length + onlyInCi.length, source.match(/\brun:/g).length);
for (const step of ['npm run typecheck:source', 'npm run check:fast', 'npm test --prefix tools/privacy-demo']) {
  assert.ok(steps.includes(step), step);
}
console.log('run-smoke-steps.test: ok');
