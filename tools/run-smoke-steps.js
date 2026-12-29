#!/usr/bin/env node

// Runs on this computer the steps that CI Smoke runs, read from its workflow file.
// CI has Linux and a fresh install; this uses the packages that are already installed.
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { resolveMergeBase } from './lib/changed-files.js';
import { resolvePolicyBaseRef } from './lib/policy-base.js';

export const WORKFLOW = '.github/workflows/check-green.yml';

// Every "run:" entry is either a step to run here or is reported as run only in CI.
export function smokeSteps(workflow, isInstalled = () => true) {
  const steps = [];
  const onlyInCi = [];
  for (const [, command] of workflow.matchAll(/^[ \t]*(?:- )?run:[ \t]*(.*)$/gm)) {
    const install = /^npm ci(?:.* --prefix (\S+))?/.exec(command);
    if (/^[|>]/.test(command) || command === '') onlyInCi.push('a step of several lines');
    else if (install && (!install[1] || isInstalled(install[1]))) onlyInCi.push(command);
    else steps.push(command);
  }
  if (!steps.length) throw new Error(`${WORKFLOW} has no steps to run.`);
  return { steps, onlyInCi };
}

export function resolveSmokePolicyBaseRef(root, environment = process.env) {
  if (environment.GITHUB_ACTIONS === 'true') {
    return resolvePolicyBaseRef([], environment);
  }
  const existing = String(environment.DOPPLER_POLICY_BASE_REF ?? '').trim();
  if (existing && !/^0+$/u.test(existing)) return existing;
  return resolveMergeBase('origin/main', root, { fallbackToHead: true, env: environment });
}

function main() {
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  const { steps, onlyInCi } = smokeSteps(readFileSync(path.join(root, WORKFLOW), 'utf8'),
    (directory) => existsSync(path.join(root, directory, 'node_modules')));
  const env = { ...process.env };
  // CI compares policy files with the commit that main had before the push.
  env.DOPPLER_POLICY_BASE_REF = resolveSmokePolicyBaseRef(root, env);
  const failed = [];
  for (const command of steps) {
    const started = Date.now();
    const result = spawnSync(command, { cwd: root, env, shell: true, encoding: 'utf8', maxBuffer: 256 * 1024 * 1024 });
    const passed = result.status === 0;
    if (!passed) failed.push(command);
    console.log(`[smoke] ${passed ? 'ok' : 'FAILED'} ${((Date.now() - started) / 1000).toFixed(1)} s: ${command}`);
    if (!passed) console.error([result.stdout, result.stderr, result.error?.message].filter(Boolean).join('\n'));
  }
  for (const command of onlyInCi) console.log(`[smoke] only in CI: ${command}`);
  console.log(`[smoke] ${steps.length - failed.length} of ${steps.length} steps passed`);
  if (failed.length) process.exitCode = 1;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
