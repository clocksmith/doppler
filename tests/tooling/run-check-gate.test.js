import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { readFileSync } from 'node:fs';
import { changedFilesSince, resolveMergeBase } from '../../tools/lib/changed-files.js';

import {
  POLICY_PATH,
  globToRegExp,
  localImportClosure,
  referencedPaths,
  scriptEntryFiles,
  selectTriggeredChecks,
  syncDerived,
  validatePolicy,
} from '../../tools/run-check-gate.js';

const pkg = JSON.parse(readFileSync('package.json', 'utf8'));
const { scripts } = pkg;
const policy = JSON.parse(readFileSync(POLICY_PATH, 'utf8'));
const selected = (files) => selectTriggeredChecks(policy, scripts, files).map((item) => item.name);

// The checked-in policy names only declared scripts and partitions them.
assert.deepEqual(validatePolicy(policy, scripts), []);
for (const name of policy.behavior) assert.ok(scripts[name], `${name} must be an npm script`);

// Glob semantics: ** crosses directories, * does not.
assert.ok(globToRegExp('**/catscan.json').test('catscan.json'));
assert.ok(globToRegExp('**/catscan.json').test('src/gpu/catscan.json'));
assert.ok(globToRegExp('src/*.d.ts').test('src/index.d.ts'));
assert.equal(globToRegExp('src/*.d.ts').test('src/gpu/device.d.ts'), false);
assert.equal(globToRegExp('src/rules/**').test('src/rulesx/a.json'), false);

// Malformed policies fail before any check runs.
const invalid = (change, declared = scripts) => validatePolicy({ ...policy, ...change }, declared).join('\n');
assert.match(invalid({ behavior: ['missing:script'] }), /missing:script" is not declared/);
assert.match(invalid({ triggered: { ...policy.triggered, 'test:unit': { inputs: ['x'] } } }), /both behavior and triggered/);
assert.match(invalid({ triggered: { ...policy.triggered, 'catscan:check': { inputs: [] } } }), /non-empty array/);
assert.match(invalid({ triggered: { ...policy.triggered, 'catscan:check': { inputs: ['x'], extra: 1 } } }), /unknown fields extra/);
assert.match(invalid({ schemaVersion: 1 }), /schemaVersion must be 2/);
assert.match(invalid({ derived: undefined }), /derived must be an array/);
assert.match(invalid({ outside: [] }), /outside must be an object/);

// A check or generator that nothing runs is refused until the policy places it.
assert.match(invalid({}, { ...scripts, 'new:check': 'node tools/new.js' }), /new:check: add it to triggered, derived or outside/);
assert.match(invalid({}, { ...scripts, 'new:sync': 'node tools/new.js' }), /new:sync: add it to triggered, derived or outside/);
assert.equal(invalid({}, { ...scripts, 'both:check': 'npm run catscan:check && npm run api:docs:check' }), '',
  'a script that only runs placed checks needs no place of its own');
assert.match(invalid({ outside: { ...policy.outside, 'catscan:check': 'a reason' } }), /catscan:check: listed outside, but the gate already runs it/);
assert.match(invalid({ outside: { ...policy.outside, 'lean:check': ' ' } }), /lean:check: outside needs a reason/);
assert.match(invalid({ outside: { ...policy.outside, 'gone:check': 'a reason' } }), /outside script "gone:check" is not declared/);
assert.match(invalid({ derived: [...policy.derived, policy.derived[0]] }), /listed twice in derived/);
assert.match(invalid({ derived: [{ sync: 'catscan:sync', check: 'lean:check' }] }), /check "lean:check" must be a triggered check/);

// Generators run in policy order, and one's output reaches the next in the same pass.
{
  const changed = new Set(['src/rules/kernels/matmul.rules.json']);
  const ran = syncDerived(policy, scripts, {
    changedFiles: () => new Set(changed),
    run: (name) => { if (name === 'runtime:closure:sync') changed.add('reports/capsule-runtime/runtime-closure.json'); },
  });
  const order = policy.derived.map((item) => item.sync);
  assert.deepEqual(ran, order.filter((name) => ran.includes(name)));
  for (const name of ['rules:bundle:sync', 'runtime:closure:sync', 'artifact:retention:sync']) assert.ok(ran.includes(name), name);
  assert.equal(ran.includes('catscan:sync'), false, 'an unaffected generator does not run');
  assert.deepEqual(syncDerived(policy, scripts, { changedFiles: () => new Set(['LICENSE']), run: assert.fail }), []);
  assert.throws(() => syncDerived(policy, scripts, {
    changedFiles: () => changed, run: () => { throw new Error('generator failed'); },
  }), /generator failed/, 'a failed generator stops the pass');
}

// A script's entry files include nested npm scripts and listed test files.
const releaseEntries = scriptEntryFiles('model-release:check', scripts);
assert.ok(releaseEntries.includes('tools/check-model-release-platform.js'));
assert.ok(releaseEntries.includes('tests/config/model-release-platform.test.js'));
assert.ok(releaseEntries.includes('tests/tooling/production-release.test.js'), 'nested production-release:check is expanded');

// Selection follows declared globs.
assert.ok(selected(['src/gpu/catscan.json']).includes('catscan:check'));
assert.ok(selected(['src/rules/inference/capability-transforms.rules.json']).includes('rules:bundle:check'));
assert.ok(selected(['src/rules/inference/capability-transforms.rules.json']).includes('capability-policy:check'));
assert.equal(selected(['src/rules/inference/capability-transforms.rules.json']).includes('catscan:check'), false);

// Selection follows each check's own code: the tool and its local imports.
assert.ok(selected(['tools/sync-catscan-index.js']).includes('catscan:check'));
const catscanClosure = localImportClosure(scriptEntryFiles('catscan:check', scripts));
for (const file of catscanClosure) {
  assert.ok(selected([file]).includes('catscan:check'), `${file} is in the catscan:check closure`);
}

// Selection follows evidence named by a referencedBy JSON file.
const promotionReferences = [...referencedPaths('tools/policies/runtime-promotion-monitoring.json')]
  .filter((file) => file !== 'tools/policies/runtime-promotion-monitoring.json' && !file.startsWith('src/') && !file.startsWith('tools/'));
for (const file of promotionReferences) {
  assert.ok(selected([file]).includes('promotion:monitoring:check'), `${file} is promotion evidence`);
}

// Every .js and .d.ts entrypoint declared in package.json exports triggers api:docs:check.
{
  const exportEntrypoints = new Set();
  (function walkExports(value) {
    if (typeof value === 'string') {
      const normalized = value.replace(/^\.\//, '');
      if (normalized.endsWith('.js') || normalized.endsWith('.d.ts')) {
        exportEntrypoints.add(normalized);
      }
    } else if (Array.isArray(value)) {
      value.forEach(walkExports);
    } else if (value && typeof value === 'object') {
      Object.values(value).forEach(walkExports);
    }
  })(pkg.exports);
  assert.ok(exportEntrypoints.size > 0, 'package.json exports must list .js/.d.ts entrypoints');
  for (const file of exportEntrypoints) {
    assert.ok(selected([file]).includes('api:docs:check'), `${file} from package.json exports must trigger api:docs:check`);
  }
}

// Test files and test-coverage-policy.json trigger unit:gpu-block:check.
assert.ok(selected(['tests/kernels/example.test.js']).includes('unit:gpu-block:check'));
assert.ok(selected(['tools/policies/test-coverage-policy.json']).includes('unit:gpu-block:check'));

// All non-src roots scanned by report-source-dependencies.js trigger source:dependencies:check.
for (const file of [
  'tools/example.js',
  'tests/example.test.js',
  'demo/example.js',
  'benchmarks/example.js',
]) {
  assert.ok(selected([file]).includes('source:dependencies:check'), `${file} must trigger source:dependencies:check`);
}

// Unrelated prose selects nothing; gate changes select every triggered check.
assert.deepEqual(selected(['LICENSE']), []);
assert.deepEqual(selected([POLICY_PATH]).sort(), Object.keys(policy.triggered).sort());
assert.deepEqual(selected(['tools/run-check-gate.js']).sort(), Object.keys(policy.triggered).sort());

// referencedPaths only returns files that exist, and a missing JSON file fails.
{
  const root = mkdtempSync(path.join(tmpdir(), 'doppler-check-gate-'));
  try {
    mkdirSync(path.join(root, 'evidence'));
    writeFileSync(path.join(root, 'evidence/receipt.json'), '{}');
    writeFileSync(path.join(root, 'policy.json'), JSON.stringify({
      present: 'evidence/receipt.json', absent: 'evidence/missing.json', prose: 'not a path',
    }));
    assert.deepEqual([...referencedPaths('policy.json', root)].sort(), ['evidence/receipt.json', 'policy.json']);
    assert.throws(() => referencedPaths('missing.json', root), /referencedBy file not found/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

// The CLI rejects ambiguous or empty selections, and fails closed on an explicit missing --base.
for (const args of [[], ['--all', '--changed'], ['--sync', '--changed'], ['--base'], ['--unknown'], ['--changed', '--base', 'refs/heads/nonexistent-base-ref', '--list']]) {
  const result = spawnSync(process.execPath, ['tools/run-check-gate.js', ...args], { encoding: 'utf8' });
  assert.notEqual(result.status, 0, `run-check-gate ${args.join(' ')} must fail`);
}
{
  const result = spawnSync(process.execPath, ['tools/run-check-gate.js', '--behavior', '--list'], { encoding: 'utf8' });
  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(JSON.parse(result.stdout).behavior, policy.behavior);
}

// Local shallow/fresh clones lacking origin/main fall back to HEAD only when opt-in default
// resolution is requested outside CI; present-but-unmergeable refs, explicit bases, and CI fail closed.
{
  const repo = mkdtempSync(path.join(tmpdir(), 'doppler-changed-files-shallow-'));
  try {
    const git = (args) => execFileSync('git', args, { cwd: repo, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] }).trim();
    git(['init', '--quiet']);
    writeFileSync(path.join(repo, 'tracked.txt'), 'a\n');
    git(['add', 'tracked.txt']);
    git(['-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-q', '-m', 'init']);
    const head = git(['rev-parse', 'HEAD']);
    writeFileSync(path.join(repo, 'tracked.txt'), 'b\n');
    writeFileSync(path.join(repo, 'untracked.txt'), 'c\n');
    assert.equal(resolveMergeBase('origin/main', repo, { fallbackToHead: true, env: {} }), head);
    assert.deepEqual([...changedFilesSince('origin/main', repo, { fallbackToHead: true, env: {} })].sort(), ['tracked.txt', 'untracked.txt']);
    assert.throws(() => changedFilesSince('origin/main', repo, { env: {} }), /git merge-base origin\/main HEAD failed/);
    assert.throws(() => changedFilesSince('origin/main', repo, { fallbackToHead: true, env: { GITHUB_ACTIONS: 'true' } }), /git merge-base origin\/main HEAD failed/);

    // Present origin/main with no common ancestor (e.g. grafted shallow HEAD) must fail visibly
    // instead of silently dropping committed changes by falling back to HEAD.
    const orphanTree = git(['write-tree']);
    const orphanCommit = git(['-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit-tree', orphanTree, '-m', 'orphan']);
    git(['update-ref', 'refs/remotes/origin/main', orphanCommit]);
    assert.throws(() => resolveMergeBase('origin/main', repo, { fallbackToHead: true, env: {} }), /git merge-base origin\/main HEAD failed/);
    assert.throws(() => changedFilesSince('origin/main', repo, { fallbackToHead: true, env: {} }), /git merge-base origin\/main HEAD failed/);
  } finally {
    rmSync(repo, { recursive: true, force: true });
  }
}

console.log('run-check-gate.test: ok');
