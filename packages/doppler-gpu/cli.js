#!/usr/bin/env node
import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

process.stderr.write("[deprecated] doppler-gpu was renamed to dopplerx. This package only forwards to dopplerx; install dopplerx and import from \"dopplerx\" instead. Migration: https://github.com/clocksmith/doppler/blob/main/docs/api/migration-0.2.md The command is now: npx dopplerx\n");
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
