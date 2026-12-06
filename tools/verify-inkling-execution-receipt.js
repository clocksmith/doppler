import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { digest, receiptStore, validateScripts } from './inkling-receipt-sources.js';

const nonnegative = v => Number.isSafeInteger(v) && v >= 0;

export function verifyTrace(trace, store) {
  const { pipelines, groups, buffers, states, events } = trace;
  const buf = id => { assert(nonnegative(id) && buffers[id], 'Missing buffer identity'); return buffers[id]; };
  const region = (id, offset, size) => assert(nonnegative(offset) && nonnegative(size) && offset + size <= buf(id).size, 'Invalid GPU byte range');
  for (const pipeline of pipelines) {
    const wgsl = store.read(pipeline.shader).toString('utf8');
    assert.match(pipeline.entryPoint, /^[A-Za-z_][A-Za-z_0-9]*$/);
    assert(wgsl.includes('@compute') && new RegExp('\\bfn\\s+' + pipeline.entryPoint + '\\s*\\(').test(wgsl), 'Missing WGSL entry point');
    if (pipeline.registeredVariant) {
      assert.equal(pipeline.registeredVariant.shaderHash, 'sha256:' + pipeline.shader.sha256, 'Registry shader differs from submitted bytes');
      assert.equal(pipeline.registeredVariant.entryPoint, pipeline.entryPoint);
      assert.deepEqual(pipeline.registeredVariant.constants, pipeline.constants);
    }
    assert(pipeline.constants && typeof pipeline.constants === 'object');
  }
  for (const group of groups) for (const e of group.entries) region(e.buffer, e.offset, e.size);
  let dispatches = 0, copies = 0, submits = 0, writes = 0;
  const commandIds = new Set(), encoderIds = new Set(), touched = new Set(), phases = new Set();
  for (const event of events) {
    if (event.op === 'write') {
      assert(['prefill', 'decode', 'request'].includes(event.phase));
      const bytes = store.read(event.data);
      region(event.buffer, event.offset, bytes.length); touched.add(event.buffer); writes++;
      continue;
    }
    assert.equal(event.op, 'submit');
    submits++;
    for (const packet of event.commandBuffers) {
      assert(nonnegative(packet.id) && !commandIds.has(packet.id) && nonnegative(packet.encoder) && !encoderIds.has(packet.encoder), 'duplicate or missing command identity');
      commandIds.add(packet.id); encoderIds.add(packet.encoder);
      let pass = false, pipeline = null, bindings = new Map();
      for (const op of packet.ops) {
        switch (op.op) {
          case 'beginComputePass': assert(!pass); pass = true; pipeline = null; bindings.clear(); break;
          case 'endComputePass': assert(pass); pass = false; break;
          case 'setPipeline': assert(pass && nonnegative(op.pipeline) && pipelines[op.pipeline]); pipeline = op.pipeline; break;
          case 'setBindGroup':
            assert(pass && nonnegative(op.index) && op.dynamicOffsets.every(nonnegative));
            if (op.group === null) bindings.delete(op.index);
            else { assert(nonnegative(op.group) && groups[op.group]); bindings.set(op.index, op.group); }
            break;
          case 'dispatch':
          case 'indirect':
            assert(pass && pipeline !== null && bindings.size > 0, 'Missing dispatch pipeline/bindings');
            if (op.op === 'dispatch') assert(op.workgroups.length === 3 && op.workgroups.every(nonnegative));
            else { region(op.buffer, op.offset, 12); touched.add(op.buffer); }
            for (const gid of bindings.values()) for (const entry of groups[gid].entries) touched.add(entry.buffer);
            phases.add(packet.origin); dispatches++;
            break;
          case 'copy':
            assert(!pass); region(op.src, op.srcOffset, op.size); region(op.dst, op.dstOffset, op.size);
            touched.add(op.src); touched.add(op.dst); copies++; break;
          case 'clear': assert(!pass); region(op.buffer, op.offset, op.size); touched.add(op.buffer); break;
          default: throw new Error('Unknown GPU command ' + op.op);
        }
      }
      assert(!pass, 'Unterminated submitted pass');
    }
  }
  assert(submits && copies && dispatches && phases.has('prefill') && phases.has('decode'), 'Missing submitted compute or copy work');
  assert.deepEqual(states.map(s => s.name), ['before-prefill', 'after-prefill', 'before-decode', 'after-decode']);
  assert.deepEqual(states.map(s => s.seqLen), [0, 13, 13, 14]);
  for (const s of states) {
    assert(s.kv.length && s.kv.length === s.slotSeqLens.length);
    for (const [i, layer] of s.kv.entries()) {
      assert.equal(layer.layerIdx, i);
      for (const id of [layer.keys, layer.values]) { assert.equal(buf(id).size, layer.capacityBytes); assert(touched.has(id), 'Unmapped K/V operation'); }
    }
    assert.deepEqual(Object.keys(s.conv).sort(), ['kConv', 'postAttnConv', 'postMlpConv', 'vConv']);
    for (const c of Object.values(s.conv)) {
      assert(c.strideBytes > 0 && c.strideBytes * s.slotSeqLens.length <= buf(c.live).size && touched.has(c.live), 'Unmapped convolution state');
      if (c.shadow !== null) assert(buf(c.shadow).size === buf(c.live).size && touched.has(c.shadow));
    }
    if (s.journal !== null) buf(s.journal);
  }
  let previousEvent = 0;
  for (const [phase, startPos, rows] of [['prefill', 0, 13], ['decode', 13, 1]]) {
    const snapshot = states.find(s => s.name === 'after-' + phase);
    const live = [...snapshot.kv.flatMap(l => [l.keys, l.values]), ...Object.values(snapshot.conv).map(c => c.live)];
    assert.equal(new Set(live).size, live.length, 'Aliased live KV/convolution roles');
    const writes = trace.slotWrites.filter(w => w.phase === phase);
    assert.deepEqual(writes.map(w => w.slot).sort((a, b) => a - b), snapshot.kv.map(l => l.layerIdx), 'Missing fixed-loop slot write callback');
    for (const w of writes) {
      assert.equal(w.startPos, startPos); assert.equal(w.rows, rows);
      assert(w.queueEventsSeenAtHostCallback >= previousEvent && w.queueEventsSeenAtHostCallback <= events.length);
      previousEvent = w.queueEventsSeenAtHostCallback;
      const layer = snapshot.kv[w.slot];
      assert.equal(w.keys, layer.keys); assert.equal(w.values, layer.values);
      assert.equal(w.firstPhysicalRow, layer.layout === 'ring' ? startPos % layer.capacityTokens : startPos);
      for (const [kind, c] of Object.entries(snapshot.conv)) {
        assert.deepEqual(w.conv[kind], { buffer: c.live, offsetBytes: w.slot * c.strideBytes, sizeBytes: c.strideBytes });
      }
    }
  }
  return { commandBuffers: commandIds.size, submits, dispatches, copies, writes, slotWrites: trace.slotWrites.length,
    pipelines: pipelines.length, buffers: buffers.length };
}

export function verifyExecutionReceipt(ref, store, root) {
  const doc = JSON.parse(store.read(ref));
  assert.equal(doc.schema, 'inkling-execution-receipt/v1');
  assert.match(doc.commit, /^[0-9a-f]{40}$/);
  assert.equal(doc.manifestHash, 'ddc09c8c476cdecd9959c531842907f43f02a7c7db65f2e2fe6f3b522bcead17');
  assert.equal(doc.manifest.sha256, doc.manifestHash);
  assert.equal(JSON.parse(store.read(doc.manifest)).modelId, 'inkling-2-mini-text-bf16-af32');
  for (const k of ['runtime', 'generator', 'global']) {
    const config = JSON.parse(store.read(doc.configs[k]));
    assert(config.inference, 'Missing effective runtime configuration');
    if (k !== 'global') {
      assert.equal(config.inference.session.prefillTokenChunkSize, 64);
      assert.equal(config.inference.session.decodeLoop.rollback, 'delta');
    }
  }
  assert.equal(doc.prefillChunk, 64);
  assert.equal(digest(JSON.stringify(doc.inputs)), '38bb5edf9183062f4f4484b456447d643c1ef841f3fd6fe15579d1ed7ef7ee3c');
  assert.deepEqual(doc.output, [68014, 3711]);
  assert.deepEqual(doc.positions, [{ name: 'prefill', position: 0, rows: 13 }, { name: 'decode', position: 13, rows: 1 }]);
  const scripts = JSON.parse(store.read(doc.scripts));
  validateScripts(scripts, store, root);
  assert(scripts.some(s => s.path?.startsWith('src/inference/')), 'No executed inference JavaScript');
  const referenceOnlyScripts = scripts.filter(s => s.sourceEvidence?.kind === 'node-bundled-reference').map(s => ({ id: s.id, origin: s.origin }));
  return { executedScripts: scripts.length, sourceVerifiedScripts: scripts.length - referenceOnlyScripts.length, referenceOnlyScripts, ...verifyTrace(JSON.parse(store.read(doc.trace)), store) };
}

export function verifyFile(path, expected, root) {
  const rows = readFileSync(path, 'utf8').trimEnd().split('\n').map(JSON.parse);
  const matches = t => rows.filter(r => r.type === t);
  const [setup] = matches('setup'), [receipt] = matches('execution-receipt');
  for (const t of ['setup', 'load', 'execution-receipt', 'experiment-complete', 'teardown']) assert.equal(matches(t).length, 1, 'Missing or duplicate ' + t);
  assert.equal(rows.at(-1).type, 'teardown'); assert.equal(matches('experiment-complete')[0].pass, true);
  assert.equal(setup.mode, 'execution-receipt'); assert.equal(setup.dirty, false); assert.equal(receipt.pass, true);
  assert.equal(receipt.root.sha256, expected, 'Independent receipt root mismatch');
  const store = receiptStore(path + '.cas'), rootDoc = JSON.parse(store.read(receipt.root));
  assert.equal(rootDoc.commit, setup.commit); assert.equal(rootDoc.manifestHash, setup.manifestHash);
  return verifyExecutionReceipt(receipt.root, store, root);
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const [path, expected, root = resolve(import.meta.dirname, '..')] = process.argv.slice(2);
  assert(path && /^[a-f0-9]{64}$/.test(expected), 'Usage: node tools/verify-inkling-execution-receipt.js RECEIPT EXPECTED_ROOT_SHA256 [SOURCE_ROOT]');
  console.log(JSON.stringify(verifyFile(path, expected, root)));
}
