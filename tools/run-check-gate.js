#!/usr/bin/env node

// Repository check gate: always-on behavior checks plus input-triggered
// mirror, drift and policy checks, and the generators of the files those checks
// compare. Policy: tools/policies/check-gate-policy.json.
import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { changedFilesSince } from './lib/changed-files.js';
import { moduleSpecifiers } from './lib/javascript-dependency-graph.js';
import { findUnlistedTests, resolveTestFiles } from './lib/node-test-suites.js';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const POLICY_PATH = 'tools/policies/check-gate-policy.json';
const GATE_FILES = [POLICY_PATH, 'tools/run-check-gate.js'];
const USAGE = 'Usage: node tools/run-check-gate.js [--behavior] [--changed [--base <ref>]] [--all] [--list] | --sync [--base <ref>] [--list]';

export function globToRegExp(glob) {
  let pattern = '';
  for (let i = 0; i < glob.length; i += 1) {
    const char = glob[i];
    if (char === '*' && glob[i + 1] === '*') {
      const slash = glob[i + 2] === '/';
      pattern += slash ? '(?:.*/)?' : '.*';
      i += slash ? 2 : 1;
    } else if (char === '*') pattern += '[^/]*';
    else if (char === '?') pattern += '[^/]';
    else pattern += /[.+^${}()|[\]\\]/.test(char) ? `\\${char}` : char;
  }
  return new RegExp(`^${pattern}$`);
}

const CHECK_SCRIPT = /(?:^|:)(?:check|verify|validate|test)(?::|$)/;
const GENERATOR_SCRIPT = /:(?:sync|generate)(?::|$)/;

// The scripts that a script runs through "npm run", itself included.
function scriptClosure(name, scripts, seen = new Set()) {
  if (seen.has(name) || !Object.hasOwn(scripts, name)) return seen;
  seen.add(name);
  for (const [, nested] of String(scripts[name]).matchAll(/(?:^|&&\s*)npm run (?:-s )?([\w:.-]+)/g)) scriptClosure(nested, scripts, seen);
  return seen;
}

// A script made only of "npm run" steps adds no check of its own.
function composes(command) {
  return command.split(/\s*&&\s*/).every((step) => /^npm run (?:-s )?[\w:.-]+$/.test(step.trim()));
}

// Every check and every generator has one place in the policy, so none can go
// stale unseen: the gate runs it, or `outside` says why the gate does not.
function validateCoverage(policy, scripts) {
  const errors = [];
  const reached = (names) => new Set(names.flatMap((name) => [...scriptClosure(name, scripts)]));
  const gated = reached([...policy.behavior, ...Object.keys(policy.triggered)]);
  const generated = reached(policy.derived.map((item) => item.sync));
  for (const [name, command] of Object.entries(scripts)) {
    if (composes(command) || command.startsWith('node tools/run-check-gate.js ')) continue;
    const runs = gated.has(name) || generated.has(name);
    const outside = Object.hasOwn(policy.outside, name);
    if (runs && outside) errors.push(`${name}: listed outside, but the gate already runs it`);
    if (!runs && !outside && (CHECK_SCRIPT.test(name) || GENERATOR_SCRIPT.test(name))) {
      errors.push(`${name}: add it to triggered, derived or outside; nothing runs it now`);
    }
  }
  return errors;
}

export function validatePolicy(policy, scripts) {
  const errors = [];
  if (policy?.schemaVersion !== 2) errors.push('schemaVersion must be 2');
  if (!Array.isArray(policy?.derived)) errors.push('derived must be an array');
  if (!policy?.outside || typeof policy.outside !== 'object' || Array.isArray(policy.outside)) errors.push('outside must be an object');
  if (!Array.isArray(policy?.behavior) || policy.behavior.length === 0) errors.push('behavior must be a non-empty array');
  if (!policy?.triggered || typeof policy.triggered !== 'object' || Array.isArray(policy.triggered)) {
    errors.push('triggered must be an object');
  }
  if (errors.length) return errors;
  for (const name of policy.behavior) {
    if (!Object.hasOwn(scripts, name)) errors.push(`behavior script "${name}" is not declared in package.json`);
    if (Object.hasOwn(policy.triggered, name)) errors.push(`script "${name}" is both behavior and triggered`);
  }
  for (const [name, entry] of Object.entries(policy.triggered)) {
    if (!Object.hasOwn(scripts, name)) errors.push(`triggered script "${name}" is not declared in package.json`);
    const unknown = Object.keys(entry ?? {}).filter((key) => !['inputs', 'referencedBy'].includes(key));
    if (unknown.length) errors.push(`${name}: unknown fields ${unknown.join(', ')}`);
    if (!Array.isArray(entry?.inputs) || entry.inputs.length === 0
      || entry.inputs.some((glob) => typeof glob !== 'string' || glob === '' || glob.startsWith('/'))) {
      errors.push(`${name}: inputs must be a non-empty array of repo-relative globs`);
    }
    if (entry?.referencedBy !== undefined && (!Array.isArray(entry.referencedBy)
      || entry.referencedBy.some((file) => typeof file !== 'string' || file.startsWith('/')))) {
      errors.push(`${name}: referencedBy must be an array of repo-relative JSON paths`);
    }
  }
  const generators = new Set();
  for (const item of policy.derived) {
    const { sync, check, ...unknown } = item ?? {};
    if (!Object.hasOwn(scripts, sync)) errors.push(`derived script "${sync}" is not declared in package.json`);
    if (!Object.hasOwn(policy.triggered, check)) errors.push(`${sync}: check "${check}" must be a triggered check`);
    if (Object.keys(unknown).length) errors.push(`${sync}: unknown fields ${Object.keys(unknown).join(', ')}`);
    if (generators.has(sync)) errors.push(`${sync}: listed twice in derived`);
    generators.add(sync);
  }
  for (const [name, reason] of Object.entries(policy.outside)) {
    if (!Object.hasOwn(scripts, name)) errors.push(`outside script "${name}" is not declared in package.json`);
    if (typeof reason !== 'string' || !reason.trim()) errors.push(`${name}: outside needs a reason`);
  }
  return errors.length ? errors : validateCoverage(policy, scripts);
}

function toRepoPath(root, absolute) {
  return path.relative(root, absolute).split(path.sep).join('/');
}

// Files a script's commands execute: tool and test entry points, tsconfig
// files, and nested npm scripts. Their local import closure is added below.
export function scriptEntryFiles(name, scripts, root = REPO_ROOT, seen = new Set()) {
  if (seen.has(name)) return [];
  seen.add(name);
  const entries = [];
  for (const command of String(scripts[name] ?? '').split(/\s*&&\s*/)) {
    const tokens = command.trim().split(/\s+/);
    if (tokens[0] === 'npm' && tokens[1] === 'run' && tokens[2]) {
      entries.push(...scriptEntryFiles(tokens[2], scripts, root, seen));
      continue;
    }
    for (let i = 1; i < tokens.length; i += 1) {
      const token = tokens[i].replace(/^['"]|['"]$/g, '');
      if (tokens[i - 1] === '--suite') entries.push(...resolveTestFiles(token, [], { root }).map((file) => toRepoPath(root, file)));
      if (tokens[0] === 'tsc' && tokens[i - 1] === '-p') entries.push(token);
      else if (/\.(?:js|json)$/.test(token) && !token.includes('*') && existsSync(path.join(root, token))) entries.push(token);
      else if (/^tests\//.test(token) && existsSync(path.join(root, token)) && statSync(path.join(root, token)).isFile()) entries.push(token);
    }
  }
  return entries;
}

export function localImportClosure(entries, root = REPO_ROOT) {
  const closure = new Set();
  const pending = [...entries];
  while (pending.length) {
    const file = pending.pop();
    if (closure.has(file)) continue;
    const absolute = path.join(root, file);
    if (!existsSync(absolute) || !statSync(absolute).isFile()) continue;
    closure.add(file);
    if (!/\.(?:js|cjs)$/.test(file)) continue;
    for (const specifier of moduleSpecifiers(readFileSync(absolute, 'utf8'), absolute)) {
      if (!specifier.startsWith('.')) continue;
      const target = toRepoPath(root, path.resolve(path.dirname(absolute), specifier.split(/[?#]/)[0]));
      if (!target.startsWith('..')) pending.push(target);
    }
  }
  return closure;
}

// Repository paths named by string values in a JSON file (evidence, receipts).
export function referencedPaths(file, root = REPO_ROOT) {
  const absolute = path.join(root, file);
  if (!existsSync(absolute)) throw new Error(`referencedBy file not found: ${file}`);
  const found = new Set([file]);
  (function walk(value) {
    if (typeof value === 'string') {
      const candidate = value.replace(/^\.\//, '').split('#')[0];
      if (/^[\w.-]+(?:\/[\w.@+-]+)+$/.test(candidate) && existsSync(path.join(root, candidate))) found.add(candidate);
    } else if (Array.isArray(value)) value.forEach(walk);
    else if (value && typeof value === 'object') Object.values(value).forEach(walk);
  })(JSON.parse(readFileSync(absolute, 'utf8')));
  return found;
}

// Exact inputs are read once per process; the checked files do not change mid-run.
const exactInputCache = new Map();
function exactInputs(name, entry, scripts, root) {
  const key = `${root}\0${name}\0${scripts[name]}\0${(entry.referencedBy ?? []).join('\0')}`;
  if (!exactInputCache.has(key)) {
    const exact = localImportClosure(scriptEntryFiles(name, scripts, root), root);
    for (const json of entry.referencedBy ?? []) for (const file of referencedPaths(json, root)) exact.add(file);
    exactInputCache.set(key, exact);
  }
  return exactInputCache.get(key);
}

export function selectTriggeredChecks(policy, scripts, changedFiles, root = REPO_ROOT) {
  const changed = [...changedFiles];
  if (changed.some((file) => GATE_FILES.includes(file))) {
    return Object.keys(policy.triggered).map((name) => ({ name, reason: 'check gate definition changed' }));
  }
  const selected = [];
  for (const [name, entry] of Object.entries(policy.triggered)) {
    const globs = entry.inputs.map(globToRegExp);
    const exact = exactInputs(name, entry, scripts, root);
    const hit = changed.find((file) => exact.has(file) || globs.some((glob) => glob.test(file)));
    if (hit) selected.push({ name, reason: hit });
  }
  return selected;
}

function parseArgs(argv) {
  const options = { behavior: false, changed: false, all: false, sync: false, list: false, base: 'origin/main', explicitBase: false };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--behavior') options.behavior = true;
    else if (arg === '--changed') options.changed = true;
    else if (arg === '--all') options.all = true;
    else if (arg === '--sync') options.sync = true;
    else if (arg === '--list') options.list = true;
    else if (arg === '--base') {
      options.base = argv[i + 1];
      options.explicitBase = true;
      if (!options.base || options.base.startsWith('--')) throw new Error('Missing value for --base');
      i += 1;
    } else throw new Error(`Unknown argument: ${arg}\n${USAGE}`);
  }
  const checks = options.behavior || options.changed || options.all;
  if (checks === options.sync) throw new Error(USAGE);
  if (options.all && options.changed) throw new Error('--all already includes every triggered check; omit --changed');
  return options;
}

// Runs each generator whose check the current change selects. The policy lists
// generators after the ones whose output they read, and the change is read again
// before each, so a generated input reaches every file made from it in one pass.
export function syncDerived(policy, scripts, { changedFiles, run, root = REPO_ROOT }) {
  const ran = [];
  for (const { sync, check } of policy.derived) {
    const only = { triggered: { [check]: policy.triggered[check] } };
    if (!selectTriggeredChecks(only, scripts, changedFiles(), root).length) continue;
    run(sync);
    ran.push(sync);
  }
  return ran;
}

function main() {
  const options = parseArgs(process.argv.slice(2));
  const { scripts } = JSON.parse(readFileSync(path.join(REPO_ROOT, 'package.json'), 'utf8'));
  const policy = JSON.parse(readFileSync(path.join(REPO_ROOT, POLICY_PATH), 'utf8'));
  const errors = validatePolicy(policy, scripts);
  if (errors.length) throw new Error(`${POLICY_PATH} is invalid:\n- ${errors.join('\n- ')}`);
  const unlisted = findUnlistedTests(execFileSync('git', ['ls-files', '-co', '--exclude-standard', '*.test.js'], { cwd: REPO_ROOT, encoding: 'utf8' }).split('\n'));
  if (unlisted.length) throw new Error(`tools/policies/test-coverage-policy.json: no suite runs these test files:\n- ${unlisted.join('\n- ')}`);

  if (options.sync) {
    const ran = syncDerived(policy, scripts, {
      changedFiles: () => changedFilesSince(options.base, REPO_ROOT, { fallbackToHead: !options.explicitBase }),
      run(name) {
        if (options.list) return;
        console.log(`[check-gate] ${name}`);
        const result = spawnSync('npm', ['run', '-s', name], { cwd: REPO_ROOT, stdio: 'inherit' });
        if (result.error || result.status !== 0) throw result.error ?? new Error(`${name} failed`);
      },
    });
    if (options.list) console.log(JSON.stringify({ base: options.base, derived: ran }, null, 2));
    else if (!ran.length) console.log('[check-gate] no generated file is affected');
    return;
  }

  let triggered = [];
  if (options.all) triggered = Object.keys(policy.triggered).map((name) => ({ name, reason: '--all' }));
  else if (options.changed) {
    triggered = selectTriggeredChecks(
      policy,
      scripts,
      changedFilesSince(options.base, REPO_ROOT, { fallbackToHead: !options.explicitBase }),
      REPO_ROOT
    );
  }
  const behavior = options.behavior || options.all ? policy.behavior : [];
  const names = [...triggered.map((item) => item.name), ...behavior];

  if (options.list) {
    console.log(JSON.stringify({ base: options.changed ? options.base : null, behavior, triggered }, null, 2));
    return;
  }
  for (const item of triggered) console.log(`[check-gate] triggered ${item.name} (${item.reason})`);
  if (!names.length) {
    console.log('[check-gate] no checks selected');
    return;
  }
  const result = spawnSync(process.execPath, ['tools/run-node-tests.js', '--scripts', ...names], {
    cwd: REPO_ROOT,
    stdio: 'inherit',
  });
  if (result.error) throw result.error;
  process.exitCode = result.status ?? 1;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    main();
  } catch (error) {
    console.error(error instanceof Error ? error.message : error);
    process.exitCode = 1;
  }
}
