import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

import { buildCatscanReport } from '../../tools/sync-catscan-index.js';

const FREEDOM = 'Any implementation is permitted if it preserves these boundaries and passes the acceptance evidence.';

function charter({ component, parent, target }) {
  const fields = {
    Parent: parent, Target: target,
    Authority: '- Owns fixture behavior.\n- Does not own neighboring fixture behavior.',
    Scope: '- The fixture component.',
    Contracts: '- Input: [Fixture evidence](evidence.txt).\n- Output: A validated fixture.',
    Invariants: '- Fixture failures remain explicit.',
    Acceptance: '- The fixture validates.\n- Evidence: [Fixture evidence](evidence.txt).',
    'Non-goals': '- Production behavior.', Freedom: FREEDOM,
  };
  return JSON.stringify({
    schema: 'deco.catscan/v1', title: 'Fixture', intro: 'Component: `' + component + '`',
    sections: Object.entries(fields).map(([heading, body]) => ({heading, level: 2, body})),
  });
}

const repositoryReport = await buildCatscanReport({ repoRoot: process.cwd() });
assert.equal(repositoryReport.ok, true, repositoryReport.errors.join('\n'));
assert.deepEqual(
  repositoryReport.records.map((record) => record.path).sort(),
  [...repositoryReport.policy.requiredCharterPaths].sort()
);

const fixtureRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'doppler-catscan-'));
try {
  await fs.mkdir(path.join(fixtureRoot, 'src'), { recursive: true });
  await fs.mkdir(path.join(fixtureRoot, 'tools', 'policies'), { recursive: true });
  await fs.mkdir(path.join(fixtureRoot, 'docs'), { recursive: true });
  await fs.writeFile(path.join(fixtureRoot, 'evidence.txt'), 'fixture evidence\n', 'utf8');
  await fs.writeFile(path.join(fixtureRoot, 'src', 'evidence.txt'), 'child evidence\n', 'utf8');

  const policy = {
    $schema: "../../src/config/schema/policy/catscan-policy.schema.json",
    schemaVersion: 1,
    source: 'doppler',
    charterFilename: 'catscan.json',
    indexPath: 'docs/component-index.json',
    maxWords: 250,
    requiredMetadata: ['Component', 'Parent'],
    requiredSections: [
      'Target',
      'Authority',
      'Scope',
      'Contracts',
      'Invariants',
      'Acceptance',
      'Non-goals',
      'Freedom',
    ],
    freedomText: FREEDOM,
    ignoredDirectories: ['node_modules', '.cache'],
    requiredCharterPaths: ['catscan.json', 'src/catscan.json'],
  };
  const policyPath = path.join(fixtureRoot, 'tools', 'policies', 'catscan-policy.json');
  const rootSource = charter({
    component: 'doppler',
    parent: 'none',
    target: 'Validate the root fixture.',
  });
  const childSource = charter({
    component: 'doppler.child',
    parent: '[Fixture](../catscan.json)',
    target: 'Validate the child fixture.',
  });
  await fs.writeFile(policyPath, `${JSON.stringify(policy, null, 2)}\n`, 'utf8');
  await fs.writeFile(path.join(fixtureRoot, 'catscan.json'), rootSource, 'utf8');
  await fs.writeFile(path.join(fixtureRoot, 'src', 'catscan.json'), childSource, 'utf8');

  // Local source snapshots are not additional repository components.
  await fs.mkdir(path.join(fixtureRoot, '.cache', 'snapshot'), { recursive: true });
  await fs.writeFile(path.join(fixtureRoot, '.cache', 'snapshot', 'catscan.json'), rootSource, 'utf8');

  const stale = await buildCatscanReport({ repoRoot: fixtureRoot, policyPath });
  assert.equal(stale.ok, false);
  assert.match(stale.errors.join('\n'), /component-index\.json is stale/);

  const valid = await buildCatscanReport({ repoRoot: fixtureRoot, policyPath, checkIndex: false });
  assert.equal(valid.ok, true, valid.errors.join('\n'));
  await fs.writeFile(valid.indexPath, valid.renderedIndex, 'utf8');
  const current = await buildCatscanReport({ repoRoot: fixtureRoot, policyPath });
  assert.equal(current.ok, true, current.errors.join('\n'));

  await fs.writeFile(
    path.join(fixtureRoot, 'src', 'catscan.json'),
    childSource.replace('`doppler.child`', '`doppler`'),
    'utf8'
  );
  const duplicate = await buildCatscanReport({ repoRoot: fixtureRoot, policyPath, checkIndex: false });
  assert.match(duplicate.errors.join('\n'), /duplicate Component ID doppler/);

  await fs.writeFile(
    path.join(fixtureRoot, 'src', 'catscan.json'),
    childSource.replace('(../catscan.json)', '(evidence.txt)'),
    'utf8'
  );
  const wrongParent = await buildCatscanReport({ repoRoot: fixtureRoot, policyPath, checkIndex: false });
  assert.match(wrongParent.errors.join('\n'), /Parent must resolve to nearest ancestor catscan\.json/);

  await fs.writeFile(
    path.join(fixtureRoot, 'src', 'catscan.json'),
    JSON.stringify({...JSON.parse(childSource), sections: JSON.parse(childSource).sections.filter(item => item.heading !== 'Scope')}),
    'utf8'
  );
  const missingSection = await buildCatscanReport({ repoRoot: fixtureRoot, policyPath, checkIndex: false });
  assert.match(missingSection.errors.join('\n'), /missing section "Scope"/);

  await fs.writeFile(
    path.join(fixtureRoot, 'src', 'catscan.json'),
    childSource.replaceAll('(evidence.txt)', '(missing.txt)'),
    'utf8'
  );
  const missingLink = await buildCatscanReport({ repoRoot: fixtureRoot, policyPath, checkIndex: false });
  assert.match(missingLink.errors.join('\n'), /link target does not exist: src\/missing\.txt/);

  policy.maxWords = 100;
  await fs.writeFile(policyPath, `${JSON.stringify(policy, null, 2)}\n`, 'utf8');
  await fs.writeFile(
    path.join(fixtureRoot, 'src', 'catscan.json'),
    childSource.replace('Validate the child fixture.', `${'word '.repeat(120)}.`),
    'utf8'
  );
  const oversized = await buildCatscanReport({ repoRoot: fixtureRoot, policyPath, checkIndex: false });
  assert.match(oversized.errors.join('\n'), /words exceeds the 100-word limit/);

  policy.maxWords = 250;
  policy.requiredCharterPaths.push('missing/catscan.json');
  await fs.writeFile(policyPath, `${JSON.stringify(policy, null, 2)}\n`, 'utf8');
  await fs.writeFile(path.join(fixtureRoot, 'src', 'catscan.json'), childSource, 'utf8');
  const missingInventory = await buildCatscanReport({ repoRoot: fixtureRoot, policyPath, checkIndex: false });
  assert.match(missingInventory.errors.join('\n'), /missing required charter: missing\/catscan\.json/);
} finally {
  await fs.rm(fixtureRoot, { recursive: true, force: true });
}

console.log('catscan-contract.test: ok');
