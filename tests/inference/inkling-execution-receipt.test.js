import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { executedJavaScript, receiptStore, validateScripts } from '../../tools/inkling-receipt-sources.js';
import { installReceiptGpu } from '../../tools/inkling-receipt-gpu.js';
import { verifyFile, verifyTrace } from '../../tools/verify-inkling-execution-receipt.js';

const testDir = mkdtempSync(join(tmpdir(), 'inkling-exec-test-'));
try {
  const cas = join(testDir, 'cas'), store = receiptStore(cas, true);
  const srcDir = join(testDir, 'src');
  mkdirSync(srcDir);
  const sourcePath = join(srcDir, 'known.mjs'), source = 'export function doubled(x) { return x * 2; }';
  writeFileSync(sourcePath, source);
  const known = await import(pathToFileURL(sourcePath));
  const savedJs = await executedJavaScript(store, testDir, () => known.doubled(7));
  assert.equal(savedJs.output, 14);
  const compiled = savedJs.scripts.find(s => s.path === 'src/known.mjs');
  assert(compiled.executed.some(fn => fn.functionName === 'doubled'));
  assert.equal(store.read(compiled.source).toString(), source);
  validateScripts(savedJs.scripts, store, testDir);
  writeFileSync(sourcePath, source + ' ');
  assert.throws(() => validateScripts(savedJs.scripts, store, testDir), /source changed/);
  writeFileSync(sourcePath, source);

  const device = {
    createShaderModule: () => ({}), createComputePipeline: () => ({}), createComputePipelineAsync: async () => ({}), createBindGroup: () => ({}),
    createCommandEncoder() {
      return { beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, end() {} }; },
        copyBufferToBuffer() {}, clearBuffer() {}, beginRenderPass() {}, finish: () => ({}) };
    },
    queue: { writeBuffer() {}, submit() {} },
  };
  const owner = installReceiptGpu(device, store), wgsl = '@compute @workgroup_size(1) fn actual_main() {}';
  const kernel = await device.createComputePipelineAsync({ compute: {
    module: device.createShaderModule({ code: wgsl }), entryPoint: 'actual_main', constants: { WIDTH: 4 } } });
  const bs = Array.from({ length: 6 }, (_, id) => ({ size: 256, usage: 16, label: 'cpu' + id }));
  const kinds = ['kConv', 'vConv', 'postAttnConv', 'postMlpConv'];
  const group = device.createBindGroup({ entries: bs.map((b, binding) => ({ binding, resource: { buffer: b, offset: 4, size: 16 } })) });
  const state = {
    currentSeqLen: 0,
    kvCache: { layers: [{ keysGPU: bs[0], valuesGPU: bs[1], seqLen: 0 }], layerSpecs: [{ layerIdx: 0, capacityBytes: 256 }] },
    loopSession: { slotSeqLens: new Int32Array(1), strides: Object.fromEntries(kinds.map(k => [k, 64])), getSlotOffsetFloats: () => 0, getBuffer: k => bs[kinds.indexOf(k) + 2] },
  };
  const foreign = device.createCommandEncoder().finish();
  owner.start();
  assert.throws(() => device.queue.submit([foreign]), /unobserved command buffer/);
  assert.throws(() => device.createCommandEncoder().beginRenderPass(), /Uncaptured GPU method/);
  for (const phase of ['prefill', 'decode']) {
    owner.phase(phase);
    owner.state('before-' + phase, state);
    const discarded = device.createCommandEncoder({ label: 'discarded' });
    discarded.clearBuffer(bs[0]); discarded.finish();
    const enc = device.createCommandEncoder({ label: phase });
    enc.copyBufferToBuffer(bs[0], 0, bs[1], 32, 16);
    const pass = enc.beginComputePass();
    pass.setPipeline(kernel); pass.setBindGroup(0, group);
    if (phase === 'decode') pass.dispatchWorkgroupsIndirect(bs[0], 4);
    else pass.dispatchWorkgroups(4, 2, 1);
    pass.end();
    device.queue.writeBuffer(bs[2], 8, new Uint16Array([9, 12, 15, 17]), 1, 2);
    owner.slotWrite({ stateSlotId: 0 }, { startPos: state.currentSeqLen, numTokens: phase === 'prefill' ? 13 : 1 }, state);
    device.queue.submit([enc.finish()]);
    state.currentSeqLen += phase === 'prefill' ? 13 : 1;
    owner.state('after-' + phase, state);
  }
  const trace = owner.finish(); owner.close();
  assert.deepEqual(verifyTrace(trace, store), { commandBuffers: 2, submits: 2, dispatches: 2, copies: 2, writes: 2, pipelines: 1, buffers: 6, slotWrites: 2 });
  assert.equal(store.read(trace.pipelines[0].shader).toString(), wgsl);
  assert.deepEqual(trace.pipelines[0].constants, { WIDTH: 4 });
  assert.deepEqual([...store.read(trace.events[0].data)], [12, 0, 15, 0]);
  assert.deepEqual(trace.events.map(x => x.op), ['write', 'submit', 'write', 'submit']);
  assert.deepEqual(trace.events[1].commandBuffers[0].ops.map(x => x.op), ['copy', 'beginComputePass', 'setPipeline', 'setBindGroup', 'dispatch', 'endComputePass']);
  assert.equal(trace.events[1].commandBuffers[0].label, 'prefill');
  const wrong = structuredClone(trace);
  wrong.pipelines[0].registeredVariant = { shaderHash: 'bad' };
  assert.throws(() => verifyTrace(wrong, store), /differs from submitted/);
  wrong.pipelines[0].registeredVariant = null;
  wrong.pipelines[0].entryPoint = 'not_present';
  assert.throws(() => verifyTrace(wrong, store), /entry point/);
  const missingBinding = structuredClone(trace);
  missingBinding.events[1].commandBuffers[0].ops[3].group = 813;
  assert.throws(() => verifyTrace(missingBinding, store));
  const ref = trace.pipelines[0].shader;
  writeFileSync(join(cas, ref.sha256), Buffer.alloc(ref.bytes, 45));
  assert.throws(() => verifyTrace(trace, store), /digest mismatch/);
  unlinkSync(join(cas, ref.sha256));
  assert.throws(() => verifyTrace(trace, store), /ENOENT/);
  const receipt = join(testDir, 'incomplete.jsonl');
  writeFileSync(receipt, JSON.stringify({ type: 'setup' }) + '\n');
  assert.throws(() => verifyFile(receipt, 'f'.repeat(64), testDir), /Missing or duplicate/);
} finally { rmSync(testDir, { recursive: true, force: true }); }
console.log('inkling-execution-receipt.test: ok');
