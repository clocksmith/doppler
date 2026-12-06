// V8 reports source text and ranges which executed in the calling process's main isolate.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { Session } from 'node:inspector/promises';
import { mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { isAbsolute, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { inspectorSource, validateScriptReference } from './inkling-inspector-source.js';

export const digest = bytes => createHash('sha256').update(bytes).digest('hex');

export function receiptStore(directory, create = false) {
  if (create) mkdirSync(directory, { mode: 0o700 });
  const written = new Set();
  function read(ref) {
    assert.match(ref.sha256, /^[0-9a-f]{64}$/);
    const bytes = readFileSync(resolve(directory, ref.sha256));
    assert.equal(bytes.length, ref.bytes, 'CAS size mismatch');
    assert.equal(digest(bytes), ref.sha256, 'CAS source digest mismatch');
    return bytes;
  }
  function put(value) {
    const bytes = Buffer.from(value), sha256 = digest(bytes);
    const ref = { sha256, bytes: bytes.length };
    if (!written.has(sha256)) {
      writeFileSync(resolve(directory, sha256), bytes, { mode: 0o600, flag: 'wx' });
      written.add(sha256);
    }
    return ref;
  }
  return { put, read, json: obj => put(JSON.stringify(obj)) };
}

export async function executedJavaScript(store, root, run) {
  const session = new Session();
  session.connect();
  try {
    const parsed = new Map();
    session.on('Debugger.scriptParsed', ({ params }) => {
      const { scriptId, url, embedderName, hasSourceURL, hash } = params;
      parsed.set(scriptId, { scriptId, url, embedderName, hasSourceURL, hash });
    });
    await session.post('Debugger.enable');
    await session.post('Profiler.enable');
    await session.post('Profiler.startPreciseCoverage', { callCount: true, detailed: true });
    const output = await run();
    const { result } = await session.post('Profiler.takePreciseCoverage');
    await session.post('Profiler.stopPreciseCoverage');
    const scripts = [];
    for (const { scriptId, url, functions } of result) {
      const executed = functions.filter(fn => fn.ranges.some(r => r.count > 0));
      if (!executed.length) continue;
      const script = { id: scriptId, ...await inspectorSource(session, scriptId, url, parsed, store), executed };
      if (url.startsWith('file:')) {
        const absolute = fileURLToPath(url);
        const path = relative(realpathSync(root), absolute);
        if (!path.startsWith('..' + '/') && path !== '..' && !isAbsolute(path)) {
          if (path === '[eval1]' || path === '[eval]') { scripts.push({ ...script, origin: 'eval' }); continue; }
          script.path = path;
          script.onDisk = store.put(readFileSync(absolute));
        } else script.externalFile = absolute.split('/').at(-1);
      } else script.origin = url.startsWith('node:') ? url : url ? 'dynamic' : 'anonymous';
      scripts.push(script);
    }
    assert(scripts.some(s => s.path), 'No executed repository source was observed');
    return { output, scripts };
  } finally { session.disconnect(); }
}

export function validateScripts(scripts, store, root) {
  assert(scripts.length > 0);
  const ids = new Set();
  for (const entry of scripts) {
    assert(!ids.has(entry.id), 'Duplicate script identity');
    ids.add(entry.id);
    validateScriptReference(entry, store);
    const bytes = store.read(entry.source);
    const textLength = entry.type === 'js' ? bytes.toString('utf8').length : bytes.length;
    assert(entry.executed.length);
    for (const fn of entry.executed) {
      assert(fn.ranges.some(r => r.count > 0));
      for (const r of fn.ranges) assert(Number.isSafeInteger(r.startOffset) && Number.isSafeInteger(r.endOffset)
        && r.startOffset >= 0 && r.endOffset >= r.startOffset && r.endOffset <= textLength);
    }
    if (entry.path) {
      assert(!isAbsolute(entry.path) && !entry.path.split('/').includes('..'));
      const disk = store.read(entry.onDisk);
      if (!entry.path.split('/').includes('node_modules') && /\.[cm]?js$/.test(entry.path)) {
        assert.equal(digest(bytes), digest(disk), 'Executed source differs from file: ' + entry.path);
      }
      assert.equal(digest(readFileSync(resolve(root, entry.path))), digest(disk), 'Working tree source changed: ' + entry.path);
    }
  }
}
