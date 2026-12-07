import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const source = JSON.parse(readFileSync(path.join(repoRoot, 'package.json'), 'utf8'));
const forward = JSON.parse(readFileSync(path.join(repoRoot, 'packages/doppler-gpu/package.json'), 'utf8'));

// The checked-in package matches its generator.
execFileSync(process.execPath, [path.join(repoRoot, 'tools/sync-doppler-gpu-forward.js'), '--check'], { stdio: 'pipe' });

assert.equal(forward.name, 'doppler-gpu');
assert.deepEqual(Object.keys(forward.dependencies), ['dopplerx']);
assert.deepEqual(Object.keys(forward.exports).sort(), Object.keys(source.exports).sort(),
  'every dopplerx subpath must be forwarded');
for (const [subpath, entry] of Object.entries(forward.exports)) {
  const target = subpath === '.' ? 'dopplerx' : `dopplerx/${subpath.slice(2)}`;
  const js = readFileSync(path.join(repoRoot, 'packages/doppler-gpu', entry.default), 'utf8');
  assert.match(js, /^import '\.\/warn\.js';$/m, `${subpath} must warn on import`);
  assert.ok(js.includes(`export * from '${target}';`), `${subpath} must re-export ${target}`);
}
assert.equal(forward.bin['doppler-gpu'], './cli.js');
assert.match(readFileSync(path.join(repoRoot, 'packages/doppler-gpu/warn.js'), 'utf8'), /renamed to dopplerx/);
console.log('doppler-gpu-forward.test: ok');
