#!/usr/bin/env node

import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { computeCanonicalSha256, hashBytesSha256 } from '../src/formats/canonical-hash.js';
import { parseJavaScriptDependencies } from './lib/javascript-dependency-graph.js';

function parseOptions(args) {
  const options = {
    root: path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'),
    urlPrefix: '',
    cachePrefix: 'doppler-demo-shell-',
    checkOnly: false,
  };
  for (let index = 0; index < args.length; index++) {
    const arg = args[index];
    if (arg === '--check') {
      options.checkOnly = true;
      continue;
    }
    if (!['--root', '--url-prefix', '--cache-prefix'].includes(arg)) {
      throw new Error(`Unknown argument: ${arg}`);
    }
    const value = args[++index];
    if (!value || value.startsWith('--')) throw new Error(`Missing value for ${arg}`);
    if (arg === '--root') options.root = path.resolve(value);
    if (arg === '--url-prefix') {
      if (!/^\/[a-z0-9-]+(?:\/[a-z0-9-]+)*$/.test(value)) throw new Error('Invalid shell URL prefix.');
      options.urlPrefix = value;
    }
    if (arg === '--cache-prefix') {
      if (!/^[a-z0-9-]+-$/.test(value)) throw new Error('Invalid shell cache prefix.');
      options.cachePrefix = value;
    }
  }
  return options;
}

const OPTIONS = parseOptions(process.argv.slice(2));
const ROOT = OPTIONS.root;
const OUTPUT = path.join(ROOT, 'demo', 'generated-shell-manifest.js');
const BUDGET_OUTPUT = path.join(ROOT, 'demo', 'generated-shell-budget.json');
// The files the one page (observatory/public/index.html) needs from this
// repository to answer offline: the runtime it imports from /doppler/src/, and
// the demo folder's styles, recorded example and recording reader. The page's
// own offline worker (observatory/public/sw.js) adds these to its own files.
// The page imports the runtime by address at run time, so its entry points are
// listed here rather than found by reading the page.
// Re-rooted on the one page (2026-12-13) when the demo's page was retired; the
// demo's page modules left the shell. Removing dependencies must lower this ceiling.
const MAX_MODULES = 781;
const MAX_TOTAL_BYTES = 10_000_000;
// Only files under these folders are kept for offline use. A file anywhere
// else stays reachable online, and a missing one still fails generation.
const SERVED_PREFIXES = ['demo/', 'src/'];
const MODULE_ROOTS = [
  'src/index-browser.js',
  'src/client/inspection.js',
  'src/tooling-exports/runtime.js',
  'demo/data/sample-inspection.js',
  'demo/ui/recording-import.js',
  'demo/ui/recording-import-worker.js',
  'demo/ui/activation-grid/recording-codec.js',
];
const DECLARED_ASSETS = [
  'demo/generated-shell-manifest.js',
  'demo/favicon.svg',
  'demo/styles/rd.css',
  'demo/styles/rd-tokens.css',
  'demo/styles/rd-primitives.css',
  'demo/styles/rd-components.css',
  'demo/ui/styles/app.css',
  'demo/ui/styles/demo-components.css',
  'demo/ui/token-inspector/styles.css',
  'demo/assets/pwa/icon-192.png',
  'demo/assets/pwa/icon-512.png',
  'demo/assets/pwa/icon-maskable-512.png',
  'src/config/runtime/profiles/default.json',
  'src/config/runtime/profiles/demo-f16-comparison.json',
];
const BARE_SPECIFIERS = new Map([
  ['dopplerx', 'src/index-browser.js'],
  ['dopplerx/compat', 'src/index-browser.js'],
  ['dopplerx/tooling/runtime', 'src/tooling-exports/runtime.js'],
  ['dopplerx/tooling/evidence', 'src/tooling-exports/evidence.js'],
]);

async function exists(filePath) {
  try {
    await fs.access(filePath);
    return true;
  } catch {
    return false;
  }
}

async function resolveSpecifier(importer, specifier) {
  if (BARE_SPECIFIERS.has(specifier)) return BARE_SPECIFIERS.get(specifier);
  if (!specifier.startsWith('.')) return null;
  const base = path.resolve(ROOT, path.dirname(importer), specifier);
  const candidates = path.extname(base)
    ? [base]
    : [`${base}.js`, path.join(base, 'index.js')];
  for (const candidate of candidates) {
    if (await exists(candidate)) {
      return path.relative(ROOT, candidate).split(path.sep).join('/');
    }
  }
  throw new Error(`${importer}: unresolved local module ${specifier}`);
}

// Imports and worker modules, but not the types that comments name.
function collectSpecifiers(source, file) {
  if (!file.endsWith('.js')) return [];
  return parseJavaScriptDependencies(source, file).edges
    .filter((edge) => edge.kind !== 'type' && (edge.kind !== 'resource' || edge.specifier.endsWith('.js')))
    .map((edge) => edge.specifier);
}

async function collectModules() {
  const pending = [...MODULE_ROOTS];
  const seen = new Set();
  while (pending.length > 0) {
    const file = pending.pop();
    if (!file || seen.has(file)) continue;
    seen.add(file);
    const source = await fs.readFile(path.join(ROOT, file), 'utf8');
    for (const specifier of collectSpecifiers(source, file)) {
      const resolved = await resolveSpecifier(file, specifier);
      if (resolved && !seen.has(resolved)) pending.push(resolved);
    }
    for (const match of source.matchAll(/\bloadJson\(\s*['"]([^'"]+\.json)['"]/g)) {
      const candidate = path.resolve(ROOT, path.dirname(file), match[1]);
      if (await exists(candidate)) {
        seen.add(path.relative(ROOT, candidate).split(path.sep).join('/'));
      }
    }
  }
  return seen;
}

function renderManifest(files, digest) {
  const urls = files.map((file) => `${OPTIONS.urlPrefix}/${file}`);
  return [
    `export const SHELL_MANIFEST_SCHEMA = 'doppler.demo-shell-manifest/v1';`,
    `export const SHELL_MANIFEST_DIGEST = '${digest}';`,
    `export const CACHE_NAME = '${OPTIONS.cachePrefix}${digest.slice(7, 23)}';`,
    `export const APP_SHELL = Object.freeze(${JSON.stringify(urls, null, 2)});`,
    '',
  ].join('\n');
}

async function main() {
  const checkOnly = OPTIONS.checkOnly;
  const modules = await collectModules();
  const reachable = [...new Set([...modules, ...DECLARED_ASSETS])].sort();
  for (const file of reachable) {
    if (!await exists(path.join(ROOT, file))) {
      throw new Error(`Declared demo shell asset does not exist: ${file}`);
    }
  }
  const files = reachable.filter((file) => SERVED_PREFIXES.some((prefix) => file.startsWith(prefix)));
  const onlineOnly = reachable.filter((file) => !files.includes(file));
  const onlineOnlyBytes = (await Promise.all(onlineOnly.map(async (file) => (await fs.stat(path.join(ROOT, file))).size)))
    .reduce((sum, size) => sum + size, 0);
  const contentEntries = await Promise.all(
    files
      .filter((file) => file !== 'demo/generated-shell-manifest.js')
      .map(async (file) => ({
        path: file,
        digest: hashBytesSha256(await fs.readFile(path.join(ROOT, file))),
      }))
  );
  const digest = computeCanonicalSha256({
    schema: 'doppler.demo-shell-manifest/v1',
    entries: contentEntries,
  });
  const moduleCount = files.filter((file) => file.endsWith('.js')).length;
  const manifestSource = renderManifest(files, digest);
  const totalBytes = (await Promise.all(
    files.map(async (file) => (
      file === 'demo/generated-shell-manifest.js'
        ? Buffer.byteLength(manifestSource)
        : (await fs.stat(path.join(ROOT, file))).size
    ))
  )).reduce((sum, size) => sum + size, 0);
  if (moduleCount > MAX_MODULES) {
    throw new Error(`Demo shell module budget exceeded: ${moduleCount} > ${MAX_MODULES}`);
  }
  if (totalBytes > MAX_TOTAL_BYTES) {
    throw new Error(`Demo shell byte budget exceeded: ${totalBytes} > ${MAX_TOTAL_BYTES}`);
  }
  const budgetSource = `${JSON.stringify({
    schema: 'doppler.demo-shell-budget-receipt/v1',
    shellManifestDigest: digest,
    fileCount: files.length,
    moduleCount,
    totalBytes,
    budgets: {
      maximumModules: MAX_MODULES,
      maximumTotalBytes: MAX_TOTAL_BYTES,
    },
    passed: true,
  }, null, 2)}\n`;
  if (checkOnly) {
    const [currentManifest, currentBudget] = await Promise.all([
      fs.readFile(OUTPUT, 'utf8'),
      fs.readFile(BUDGET_OUTPUT, 'utf8'),
    ]);
    if (currentManifest !== manifestSource || currentBudget !== budgetSource) {
      throw new Error('Generated demo shell evidence is stale; run npm run demo:shell:generate.');
    }
  } else {
    await fs.writeFile(OUTPUT, manifestSource, 'utf8');
    await fs.writeFile(BUDGET_OUTPUT, budgetSource, 'utf8');
  }
  console.log(`demo shell manifest: ${files.length} files, ${moduleCount} modules, ${totalBytes} bytes (${digest})`);
  console.log(`reachable but not precached: ${onlineOnly.length} files, ${onlineOnlyBytes} bytes`);
}

await main();
