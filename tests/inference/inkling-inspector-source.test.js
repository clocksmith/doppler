import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { Session } from 'node:inspector/promises';
import { inspect } from 'node:util';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { executedJavaScript, receiptStore, validateScripts } from '../../tools/inkling-receipt-sources.js';
import { inspectorSource } from '../../tools/inkling-inspector-source.js';

if (!process.argv.includes('--probe')) {
  execFileSync(process.execPath, ['--no-node-snapshot', fileURLToPath(import.meta.url), '--probe'], { stdio: 'inherit' });
} else {
  const dir = mkdtempSync(resolve(tmpdir(), 'inkling-inspector-')), root = resolve(import.meta.dirname, '../..');
  const store = receiptStore(dir);
  try {
    const { scripts } = await executedJavaScript(store, root, async () => {
      await import('node:diagnostics_channel');
      inspect(new Set(['source probe']), { showHidden: true, colors: true });
      await new Promise(done => setTimeout(done, 2));
    });
    validateScripts(scripts, store, root);
    const target = scripts.find(s => s.origin === 'node:internal/per_context/primordials');
    assert(target?.executed.length);
    const repo = scripts.find(s => s.path === 'tests/inference/inkling-inspector-source.test.js');
    assert(repo && !repo.sourceEvidence && repo.source.sha256 === repo.onDisk.sha256);
    const session = new Session();
    session.connect();
    try {
      const parsed = new Map();
      session.on('Debugger.scriptParsed', ({ params }) => parsed.set(params.scriptId, params));
      await session.post('Debugger.enable');
      // Reproduce source disappearance even on Node builds that expose this startup script.
      // Preserve the same isolate and the genuine Inspector responses for all identity checks.
      const ids = new Set([target.id, repo.id]);
      const unavailable = { post(method, args) {
        if (method === 'Debugger.getScriptSource' && ids.has(args.scriptId)) throw Object.assign(
          new Error('Inspector error -32000: No script for id: ' + args.scriptId), { code: 'ERR_INSPECTOR_COMMAND' });
        return session.post(method, args);
      } };
      parsed.delete(target.id);
      const fallback = await inspectorSource(unavailable, target.id, target.origin, parsed, store);
      assert.equal(fallback.sourceEvidence.kind, 'node-bundled-reference');
      assert.deepEqual(fallback.sourceEvidence.anchors.map(a => [a.name, a.scriptId]), [['SafeMap', target.id], ['SafeSet', target.id]]);
      const script = { ...target, ...fallback };
      validateScripts([script], store, root);
      const wrongLocation = structuredClone(script);
      wrongLocation.sourceEvidence.anchors[0].lineNumber++;
      assert.throws(() => validateScripts([wrongLocation], store, root), /differs from bundled/);
      const missingAnchor = structuredClone(script);
      missingAnchor.sourceEvidence.anchors.pop();
      assert.throws(() => validateScripts([missingAnchor], store, root));
      // Same URL attached to a different ID cannot inherit Node's reference proof.
      await assert.rejects(() => inspectorSource(unavailable, '8000000', target.origin, parsed, store), /different script/);
      const repoUrl = new URL(import.meta.url).href;
      const exact = await inspectorSource(unavailable, repo.id, repoUrl, parsed, store);
      assert.equal(exact.sourceEvidence.kind, 'parsed-sha256');
      assert.deepEqual(exact.source, repo.source);
      parsed.set(repo.id, { ...parsed.get(repo.id), hash: '0'.repeat(64) });
      await assert.rejects(() => inspectorSource(unavailable, repo.id, repoUrl, parsed, store), /does not match/);
      parsed.delete(repo.id);
      for (const url of [repoUrl, '', 'node:internal/not-a-proven-owner']) {
        await assert.rejects(() => inspectorSource(unavailable, repo.id, url, parsed, store), /Missing Inspector source/);
      }
    } finally { session.disconnect(); }
  } finally { rmSync(dir, { recursive: true, force: true }); }
}
console.log('inkling-inspector-source.test: ok');
