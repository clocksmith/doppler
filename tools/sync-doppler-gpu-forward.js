#!/usr/bin/env node
// Generates packages/doppler-gpu: the former package name, published only to
// forward installs and imports to dopplerx with a deprecation warning.
// Usage: node tools/sync-doppler-gpu-forward.js [--check]
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outDir = path.join(repoRoot, 'packages', 'doppler-gpu');
const FORWARD_VERSION = '0.8.0';
// Oldest published dopplerx whose export list matches the subpaths forwarded here.
const DOPPLERX_RANGE = '^0.2.10';
const check = process.argv.includes('--check');

const source = JSON.parse(await fs.readFile(path.join(repoRoot, 'package.json'), 'utf8'));
const NOTICE = 'doppler-gpu was renamed to dopplerx. This package only forwards to dopplerx; '
  + 'install dopplerx and import from "dopplerx" instead. '
  + 'Migration: https://github.com/clocksmith/doppler/blob/main/docs/api/migration-0.2.md';

function fileStem(subpath) {
  return subpath === '.' ? 'index' : subpath.slice(2).replace(/\//g, '__');
}

const files = new Map();
const exportsMap = {};
for (const subpath of Object.keys(source.exports)) {
  const target = subpath === '.' ? 'dopplerx' : `dopplerx/${subpath.slice(2)}`;
  const stem = fileStem(subpath);
  files.set(`${stem}.js`, `import './warn.js';\nexport * from '${target}';\n`);
  files.set(`${stem}.d.ts`, `export * from '${target}';\n`);
  exportsMap[subpath] = { types: `./${stem}.d.ts`, default: `./${stem}.js` };
}

files.set('warn.js', `const NOTICE = ${JSON.stringify(NOTICE)};
const key = Symbol.for('doppler-gpu.forward.warned');
if (!globalThis[key]) {
  globalThis[key] = true;
  if (typeof process !== 'undefined' && typeof process.emitWarning === 'function') {
    process.emitWarning(NOTICE, { type: 'DeprecationWarning', code: 'DOPPLER_GPU_RENAMED' });
  } else if (typeof console !== 'undefined') {
    console.warn(\`[deprecated] \${NOTICE}\`);
  }
}
`);

files.set('cli.js', `#!/usr/bin/env node
import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

process.stderr.write(${JSON.stringify(`[deprecated] ${NOTICE} The command is now: npx dopplerx\n`)});
// dopplerx's root entry is src/capsule-runtime.js; the quickstart sits beside it
// and runs only as the entry script, so start it as one.
const runtimeEntry = fileURLToPath(import.meta.resolve('dopplerx'));
const quickstart = path.join(path.dirname(runtimeEntry), 'cli', 'doppler-quickstart.js');
const child = spawn(process.execPath, [quickstart, ...process.argv.slice(2)], { stdio: 'inherit' });
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => child.kill(signal));
child.on('exit', (code, signal) => {
  if (signal) process.kill(process.pid, signal);
  else process.exit(code ?? 1);
});
`);

const pkg = {
  name: 'doppler-gpu',
  version: FORWARD_VERSION,
  description: `Deprecated: renamed to dopplerx. Forwards every import and the doppler-gpu command to dopplerx.`,
  type: 'module',
  main: './index.js',
  types: './index.d.ts',
  exports: exportsMap,
  bin: { 'doppler-gpu': './cli.js' },
  files: [...[...files.keys()].sort(), 'README.md'],
  dependencies: { dopplerx: DOPPLERX_RANGE },
  engines: source.engines,
  license: source.license,
  repository: source.repository,
  keywords: ['deprecated', 'dopplerx'],
};
files.set('package.json', `${JSON.stringify(pkg, null, 2)}\n`);

files.set('README.md', `# doppler-gpu (deprecated)

**\`doppler-gpu\` was renamed to [\`dopplerx\`](https://www.npmjs.com/package/dopplerx).**

This package contains no runtime. Version ${FORWARD_VERSION} depends on \`dopplerx\` and
re-exports it, so existing imports keep working, and every import prints a
deprecation warning. The \`doppler-gpu\` command runs the \`dopplerx\` quickstart.

Move to the current package:

\`\`\`sh
npm uninstall doppler-gpu
npm install dopplerx
\`\`\`

Then replace \`doppler-gpu\` with \`dopplerx\` in import specifiers; subpaths keep
their names (\`doppler-gpu/host\` becomes \`dopplerx/host\`). Subpaths that
\`doppler-gpu\` 0.7.x had already removed are not restored. See the
[migration guide](https://github.com/clocksmith/doppler/blob/main/docs/api/migration-0.2.md).

Versions 0.7.8 and earlier are the former runtime itself and are also deprecated.
`);

let stale = [];
if (check) {
  for (const [name, text] of files) {
    const current = await fs.readFile(path.join(outDir, name), 'utf8').catch(() => null);
    if (current !== text) stale.push(name);
  }
  const present = await fs.readdir(outDir).catch(() => []);
  stale.push(...present.filter((name) => !files.has(name)).map((name) => `${name} (unexpected)`));
  if (stale.length) {
    console.error(`[doppler-gpu-forward] out of date: ${stale.join(', ')}. Run node tools/sync-doppler-gpu-forward.js`);
    process.exit(1);
  }
  console.log('[doppler-gpu-forward] up to date');
} else {
  await fs.rm(outDir, { recursive: true, force: true });
  await fs.mkdir(outDir, { recursive: true });
  for (const [name, text] of files) {
    await fs.writeFile(path.join(outDir, name), text, { mode: name === 'cli.js' ? 0o755 : 0o644 });
  }
  console.log(`[doppler-gpu-forward] wrote ${files.size} files to packages/doppler-gpu`);
}
