import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { join, resolve, sep } from 'node:path';

const { suites, outsideSuites } = JSON.parse(readFileSync(
  new URL('../policies/test-coverage-policy.json', import.meta.url), 'utf8'
));

// Test files that no suite runs and no `outsideSuites` entry explains.
export function findUnlistedTests(files, policy = { suites, outsideSuites }) {
  const listed = [...Object.values(policy.suites).flatMap((suite) => suite.roots), ...Object.keys(policy.outsideSuites)];
  return files.filter((file) => file.endsWith('.test.js')
    && !listed.some((entry) => file === entry || file.startsWith(`${entry}/`)));
}

// A suite that must not open a GPU device: its processes cannot load the GPU packages.
export function blocksGpuPackages(suiteName, policy = { suites }) {
  const value = policy.suites[suiteName]?.gpuPackages;
  if (value !== undefined && value !== 'blocked') {
    throw new Error(`Suite "${suiteName}": gpuPackages must be "blocked" or absent, not ${JSON.stringify(value)}`);
  }
  return value === 'blocked';
}

export function resolveTestFiles(suiteName, directories = [], { includePending = false, root = process.cwd() } = {}) {
  if (!Object.hasOwn(suites, suiteName)) {
    throw new Error(`Unknown --suite "${suiteName}". Valid suites: ${Object.keys(suites).join(', ')}`);
  }
  const suite = suites[suiteName];
  const roots = directories.length ? directories : suite.roots;
  // excludeSuites keeps an opt-in suite's file list in one place instead of repeating it in excludeRoots.
  const excludedSuiteRoots = (suite.excludeSuites ?? []).flatMap((name) => {
    if (!Object.hasOwn(suites, name)) throw new Error(`Suite "${suiteName}" excludes unknown suite "${name}"`);
    return suites[name].roots;
  });
  const excluded = directories.length ? [] : [...suite.excludeRoots, ...excludedSuiteRoots].map((dir) => resolve(root, dir));
  const files = new Set();
  function collect(file, explicit = false) {
    if (excluded.some((dir) => file === dir || file.startsWith(`${dir}${sep}`))) return;
    if (!existsSync(file)) throw new Error(`Test path not found: ${file}`);
    if (statSync(file).isFile()) {
      if (!file.endsWith('.test.js')) {
        if (explicit) throw new Error(`Test file must end with .test.js: ${file}`);
        return;
      }
      if (explicit || includePending || !file.endsWith('.pending.test.js')) files.add(file);
      return;
    }
    for (const entry of readdirSync(file, { withFileTypes: true })) {
      if (entry.name.startsWith('.') || entry.isSymbolicLink()) continue;
      if (entry.isDirectory() || entry.isFile()) collect(join(file, entry.name));
    }
  }
  for (const path of roots) collect(resolve(root, path), true);
  return [...files].sort();
}
