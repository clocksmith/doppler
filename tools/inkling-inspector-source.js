// A Node bootstrap script can execute without a Debugger script object. Only the
// primordials reference below accepts that case, after checking live V8 function locations.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const primordials = 'node:internal/per_context/primordials';
const inspectModule = 'node:internal/util/inspect';
const names = ['SafeMap', 'SafeSet'];

function sourceAt(text, location, fragment) {
  assert(Number.isSafeInteger(location.lineNumber) && location.lineNumber >= 0);
  assert(Number.isSafeInteger(location.columnNumber) && location.columnNumber >= 0);
  const lines = text.split('\n');
  assert(location.lineNumber < lines.length && location.columnNumber <= lines[location.lineNumber].length);
  return lines.slice(location.lineNumber).join('\n').startsWith(fragment, location.columnNumber);
}

export function validateScriptReference(entry, store) {
  if (!entry.sourceEvidence) return;
  const proof = entry.sourceEvidence;
  if (proof.kind === 'parsed-sha256') {
    assert.equal(proof.id, entry.id); assert.equal(proof.hash, entry.source.sha256);
    return;
  }
  assert.equal(proof.kind, 'node-bundled-reference');
  assert.equal(entry.origin, primordials);
  assert(!entry.path && !entry.externalFile && entry.type === 'js');
  assert.equal(proof.reason, 'V8 did not expose whole executed script source or hash');
  assert.equal(proof.owner.url, inspectModule);
  assert(proof.owner.id !== entry.id && store.read(proof.owner.source).length > 0);
  assert.equal(proof.owner.source.sha256, proof.owner.parsedSha256);
  const text = store.read(entry.source).toString('utf8');
  assert.deepEqual(proof.anchors.map(a => a.name), names);
  for (const a of proof.anchors) {
    assert.equal(a.scriptId, entry.id);
    assert(a.text.startsWith('class ' + a.name + ' extends '));
    assert(sourceAt(text, a, a.text), 'Live primordial definition differs from bundled reference');
  }
}

export async function inspectorSource(session, scriptId, url, parsed, store) {
  let error;
  try {
    const s = await session.post('Debugger.getScriptSource', { scriptId });
    const wasm = typeof s.bytecode === 'string';
    return { type: wasm ? 'wasm' : 'js', source: store.put(wasm ? Buffer.from(s.bytecode, 'base64') : s.scriptSource) };
  } catch (e) {
    if (e.code !== 'ERR_INSPECTOR_COMMAND' || !e.message.endsWith('Inspector error -32000: No script for id: ' + scriptId)) throw e;
    error = e;
  }
  // A matching V8 digest binds the available bytes to this same script, even if
  // the Debugger lost its source object after reporting scriptParsed.
  const meta = parsed.get(scriptId);
  const builtin = url.startsWith('node:internal/');
  const natives = builtin ? process.binding('natives') : null;
  if (meta) {
    assert.equal(meta.url, url); assert.equal(meta.scriptId, scriptId);
    let bytes;
    if (url.startsWith('file:')) bytes = readFileSync(fileURLToPath(url));
    else if (builtin && meta.embedderName === url && meta.hasSourceURL === false) bytes = natives[url.slice(5)];
    if (!bytes) throw error;
    const source = store.put(bytes);
    assert.equal(source.sha256, meta.hash, 'Available source does not match V8 parsed hash for ' + url);
    return { type: 'js', source, sourceEvidence: { kind: 'parsed-sha256', id: scriptId, hash: meta.hash } };
  }
  if (url !== primordials) throw new Error('Missing Inspector source and parsed hash for ' + url + ' (script ' + scriptId + ')', { cause: error });

  // A coverage URL or matching numeric ID in another process is insufficient.
  // Ask the same isolate which script owns the live SafeMap and SafeSet closed
  // over by Node's built-in util.inspect, itself pinned to its V8 source hash.
  const props = object => session.post('Runtime.getProperties', { objectId: object.objectId, ownProperties: true });
  const property = (items, name) => {
    const match = items.find(item => item.name === name);
    assert(match, 'Missing Inspector evidence ' + name);
    return match.value;
  };
  const inspect = await session.post('Runtime.evaluate', { expression: 'process.getBuiltinModule("node:util").inspect',
    objectGroup: 'inkling-builtin-source', throwOnSideEffect: false });
  try {
    const ownerProps = await props(inspect.result);
    const location = property(ownerProps.internalProperties, '[[FunctionLocation]]').value;
    const ownerMeta = parsed.get(location.scriptId);
    assert(ownerMeta?.url === inspectModule && ownerMeta.embedderName === inspectModule && ownerMeta.hasSourceURL === false);
    const ownerSource = store.put(natives[inspectModule.slice(5)]);
    assert.equal(ownerSource.sha256, ownerMeta.hash, 'Built-in inspect owner differs from V8 parsed source');
    const scopes = await props(property(ownerProps.internalProperties, '[[Scopes]]'));
    const anchors = [];
    for (const scope of scopes.result) {
      if (scope.value?.description !== 'Closure') continue;
      const closure = (await props(scope.value)).result;
      if (!names.every(name => closure.some(v => v.name === name))) continue;
      for (const name of names) {
        const target = property(closure, name);
        const at = property((await props(target)).internalProperties, '[[FunctionLocation]]').value;
        assert.equal(at.scriptId, scriptId, 'Live primordial belongs to a different script');
        const res = await session.post('Runtime.callFunctionOn', { objectId: target.objectId,
          functionDeclaration: 'function() { return Function.prototype.toString.call(this) }', returnByValue: true });
        anchors.push({ name, ...at, text: res.result.value });
      }
      break;
    }
    const source = store.put(natives[primordials.slice(5)]);
    const sourceEvidence = { kind: 'node-bundled-reference', reason: 'V8 did not expose whole executed script source or hash',
      owner: { url: inspectModule, id: location.scriptId, source: ownerSource, parsedSha256: ownerMeta.hash }, anchors };
    const entry = { id: scriptId, origin: url, source, type: 'js', sourceEvidence };
    validateScriptReference(entry, store);
    return { source, type: 'js', sourceEvidence };
  } finally { await session.post('Runtime.releaseObjectGroup', { objectGroup: 'inkling-builtin-source' }); }
}
