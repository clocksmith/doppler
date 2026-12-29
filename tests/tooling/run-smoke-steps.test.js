import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { resolveSmokePolicyBaseRef, smokeSteps, WORKFLOW } from '../../tools/run-smoke-steps.js';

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

// A local fresh/shallow clone without origin/main resolves policy base to HEAD,
// while present-but-unmergeable origin/main, explicit refs, and CI stay fail-closed.
{
  const repo = mkdtempSync(path.join(tmpdir(), 'doppler-smoke-shallow-'));
  try {
    const git = (args) => execFileSync('git', args, { cwd: repo, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] }).trim();
    git(['init', '--quiet']);
    writeFileSync(path.join(repo, 'README.md'), 'shallow fixture\n');
    git(['add', 'README.md']);
    git(['-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-q', '-m', 'init']);
    const head = git(['rev-parse', 'HEAD']);
    assert.equal(resolveSmokePolicyBaseRef(repo, {}), head);
    assert.equal(resolveSmokePolicyBaseRef(repo, { DOPPLER_POLICY_BASE_REF: '0000000000000000000000000000000000000000' }), head);
    assert.equal(resolveSmokePolicyBaseRef(repo, { DOPPLER_POLICY_BASE_REF: 'explicit-ref' }), 'explicit-ref');
    assert.throws(() => resolveSmokePolicyBaseRef(repo, { GITHUB_ACTIONS: 'true' }), /CI requires DOPPLER_POLICY_BASE_REF/);
    assert.equal(resolveSmokePolicyBaseRef(repo, { GITHUB_ACTIONS: 'true', DOPPLER_POLICY_BASE_REF: 'ci-base-sha' }), 'ci-base-sha');

    // Present origin/main with shared history: CI still refuses missing or all-zero base.
    git(['update-ref', 'refs/remotes/origin/main', head]);
    assert.equal(resolveSmokePolicyBaseRef(repo, {}), head);
    assert.throws(() => resolveSmokePolicyBaseRef(repo, { GITHUB_ACTIONS: 'true' }), /CI requires DOPPLER_POLICY_BASE_REF/);
    assert.throws(() => resolveSmokePolicyBaseRef(repo, {
      GITHUB_ACTIONS: 'true',
      DOPPLER_POLICY_BASE_REF: '0000000000000000000000000000000000000000',
    }), /CI requires DOPPLER_POLICY_BASE_REF/);

    // Present origin/main with no shared ancestor must fail visibly rather than falling back to HEAD.
    const orphanTree = git(['write-tree']);
    const orphanCommit = git(['-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit-tree', orphanTree, '-m', 'orphan']);
    git(['update-ref', 'refs/remotes/origin/main', orphanCommit]);
    assert.throws(() => resolveSmokePolicyBaseRef(repo, {}), /git merge-base origin\/main HEAD failed/);
  } finally {
    rmSync(repo, { recursive: true, force: true });
  }
}

console.log('run-smoke-steps.test: ok');
