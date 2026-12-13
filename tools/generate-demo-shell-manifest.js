#!/usr/bin/env node

import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import activityPreviews from '../demo/ui/activation-grid/previews.json' with { type: 'json' };
import { computeCanonicalSha256, hashBytesSha256 } from '../src/formats/canonical-hash.js';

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
const WORKER_OUTPUT = path.join(ROOT, 'demo', 'sw.js');
const WORKER_SHELL_START = '// BEGIN GENERATED DEMO SHELL';
const WORKER_SHELL_END = '// END GENERATED DEMO SHELL';
// The retained 797-module shell gains 27 reachable runtime owners: Flash-Next
// hyper-connections, QSA/PLE and expert paging; shard-load policy, video feature
// concatenation and vision admission. A clean committed-source audit adds
// 259,273 shell bytes (9,419,783 total). Keep the byte limit unchanged and match
// the audited runtime closure. Activation capture adds three modules and live
// precision comparison adds one, for 828 total. Removing dependencies must
// lower this ceiling; the ten-megabyte byte limit remains unchanged.
// Six added owners: activity capture, weight observation, linear-state capture, grid projections, recording validation and binary recording interchange.
// One presentation owner for the capture-backed model-path diagram. Remove this
// allowance if demo/ui/activation-grid/paths.js is removed or inlined. Byte limit unchanged.
// Bundled tokenizer normalization (26a81570) adds one reachable owner. Remove
// this allowance if bundled/normalizer.js leaves the shell; byte limit unchanged.
// Files outside demo/ and src/ are no longer precached (see SERVED_PREFIXES), which
// removed the 33 kernel-suite modules under tests/ and 1.79 MB; the ceiling follows.
// Four reachable runtime owners landed after the ceiling was set, and the shell
// had not been regenerated: layer projection (client/model-host/layer-projection.js,
// inference/pipelines/text/generator/hidden-projection.js), budgeted pool
// retirement (memory/sequence-retirement.js) and the capability filter that lets
// devices without subgroups compile plain kernels (gpu/kernels/shader-capability-filter.js).
// Remove an allowance when its module leaves the shell. Byte limit unchanged.
// e8b8edd2 has 833 reachable modules (the prior 809 budget was stale).
// The reviewed concern extraction adds 21; generated manifests enumerate all 854.
// Subsequent runtime owners add 15 reachable modules (869 total): GPT-OSS per-loader
// dequant cache, BPE indexed adjacent merges, execution-graph transform split +
// capability resolver, authenticated piece gather/lanes/timings/range loaders,
// routed-expert prefill + tiered/mapped expert residency + expert-loading stats,
// buffer-pool readback, and fused hyper-connection up projection.
// This changes file boundaries and runtime owners; retain the existing byte limit.
// The bounded recording reader, its offline worker and cancellable model host add three modules.
// Load-time legacy enum canonicalization (config/legacy-enum-values.js, 5a31eec83) adds one; remove it with that table.
// Drop the Node-only quickstart cache; add bind-group caching, prefill scheduling
// and ordered buffer reuse. The audited closure is now 891; keep the byte cap.
// Fixed-loop delta rollback (7518217c8 / a7dd76393) adds one reachable owner:
// src/inference/kv-cache/mixed-row-journal.js (5,295 bytes), imported by
// src/inference/pipelines/text/loop/loop-transaction.js. Keep the byte cap.
// Split stat verification (7e9b2edef) adds one reachable owner:
// src/storage/node-stat-verification.js. Remove the allowance if it leaves the shell.
const MAX_MODULES = 893;
const MAX_TOTAL_BYTES = 10_000_000;
// The worker answers only requests under these folders (isDemoAsset in demo/sw.js).
// A file anywhere else would be downloaded at install and never served from the
// cache, so it is not part of the shell. It stays reachable online, and a missing
// one still fails generation.
const SERVED_PREFIXES = ['demo/', 'src/'];
const MODULE_ROOTS = [
  'demo/demo.js',
  'demo/ui/recording-import-worker.js',
  'demo/sw.js',
];
const DECLARED_ASSETS = [
  'demo/generated-shell-manifest.js',
  'demo/index.html',
  'demo/pwa-manifest.json',
  'demo/favicon.svg',
  'demo/examples.json',
  'demo/styles/rd.css',
  'demo/styles/rd-tokens.css',
  'demo/styles/rd-primitives.css',
  'demo/styles/rd-components.css',
  'demo/ui/styles/app.css',
  'demo/ui/styles/demo-components.css',
  'demo/ui/word-quality/styles.css',
  'demo/ui/xray/styles.css',
  'demo/ui/token-inspector/styles.css',
  'demo/ui/activation-grid/styles.css',
  ...activityPreviews.map(({ mode }) => `demo/assets/activity-preview-${mode}.png`),
  'demo/assets/pwa/icon-192.png',
  'demo/assets/pwa/icon-512.png',
  'demo/assets/pwa/icon-maskable-512.png',
  'demo/assets/pwa/shortcut-new-96.png',
  'demo/assets/pwa/shortcut-xray-96.png',
  'demo/assets/pwa/screenshot-desktop.png',
  'src/config/runtime/profiles/default.json',
  'src/config/runtime/profiles/demo-f16-comparison.json',
  'src/config/runtime/profiles/throughput.json',
  'src/config/runtime/profiles/verbose-trace.json',
  'src/config/runtime/profiles/production.json',
  'src/config/runtime/profiles/low-memory.json',
  'src/config/runtime/profiles/trace-layers.json',
];
const BARE_SPECIFIERS = new Map([
  ['dopplerx', 'src/index-browser.js'],
  ['dopplerx/compat', 'src/index-browser.js'],
  ['dopplerx/tooling/runtime', 'src/tooling-exports/runtime.js'],
  ['dopplerx/tooling/evidence', 'src/tooling-exports/evidence.js'],
]);
const SPECIFIER_PATTERNS = [
  /\b(?:import|export)\s+(?:[^'"]*?\sfrom\s*)?['"]([^'"]+)['"]/g,
  /\bimport\s*\(\s*['"]([^'"]+)['"]\s*\)/g,
];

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

function collectSpecifiers(source) {
  const values = [];
  for (const pattern of SPECIFIER_PATTERNS) {
    pattern.lastIndex = 0;
    for (const match of source.matchAll(pattern)) values.push(match[1]);
  }
  return values;
}

async function collectModules() {
  const pending = [...MODULE_ROOTS];
  const seen = new Set();
  while (pending.length > 0) {
    const file = pending.pop();
    if (!file || seen.has(file)) continue;
    seen.add(file);
    const source = await fs.readFile(path.join(ROOT, file), 'utf8');
    for (const specifier of collectSpecifiers(source)) {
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

function replaceWorkerShell(source, manifestSource) {
  const start = source.indexOf(WORKER_SHELL_START);
  const end = source.indexOf(WORKER_SHELL_END);
  if (start < 0 || end < start
    || source.indexOf(WORKER_SHELL_START, start + WORKER_SHELL_START.length) >= 0
    || source.indexOf(WORKER_SHELL_END, end + WORKER_SHELL_END.length) >= 0) {
    throw new Error('Service worker must contain exactly one generated shell block.');
  }
  // The same declarations work without ESM syntax in a legacy classic worker.
  const declarations = manifestSource.replace(/^export /gm, '');
  return source.slice(0, start) + WORKER_SHELL_START + '\n'
    + declarations + WORKER_SHELL_END + source.slice(end + WORKER_SHELL_END.length);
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
  const currentWorker = await fs.readFile(WORKER_OUTPUT, 'utf8');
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
        // Exclude the generated block from its own digest, not the worker's
        // executable behavior. This keeps generation deterministic and acyclic.
        digest: hashBytesSha256(file === 'demo/sw.js'
          ? Buffer.from(replaceWorkerShell(currentWorker, ''))
          : await fs.readFile(path.join(ROOT, file))),
      }))
  );
  const digest = computeCanonicalSha256({
    schema: 'doppler.demo-shell-manifest/v1',
    entries: contentEntries,
  });
  const moduleCount = files.filter((file) => file.endsWith('.js')).length;
  const manifestSource = renderManifest(files, digest);
  const workerSource = replaceWorkerShell(currentWorker, manifestSource);
  const totalBytes = (await Promise.all(
    files.map(async (file) => (
      file === 'demo/generated-shell-manifest.js'
        ? Buffer.byteLength(manifestSource)
        : file === 'demo/sw.js'
          ? Buffer.byteLength(workerSource)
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
    if (currentManifest !== manifestSource || currentBudget !== budgetSource || currentWorker !== workerSource) {
      throw new Error('Generated demo shell evidence is stale; run npm run demo:shell:generate.');
    }
  } else {
    await fs.writeFile(WORKER_OUTPUT, workerSource, 'utf8');
    await fs.writeFile(OUTPUT, manifestSource, 'utf8');
    await fs.writeFile(BUDGET_OUTPUT, budgetSource, 'utf8');
  }
  console.log(`demo shell manifest: ${files.length} files, ${moduleCount} modules, ${totalBytes} bytes (${digest})`);
  console.log(`reachable but not precached: ${onlineOnly.length} files, ${onlineOnlyBytes} bytes`);
}

await main();
