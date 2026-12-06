import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { CommandRecorder } from '../../src/gpu/command-recorder.js';
import { dispatchSummary, selectDispatches, traceKernelRequest } from '../../tools/inkling-kernel-timestamps.js';
import { checkKernelCalls, runInklingKernelProfile } from '../../tools/inkling-kernel-profile.js';

// CPU-only WebGPU command execution: query writes and resolves execute only at submit.
globalThis.GPUBufferUsage ??= { QUERY_RESOLVE: 1, COPY_SRC: 2, COPY_DST: 4, MAP_READ: 8 };
globalThis.GPUMapMode ??= { READ: 1 };
function makeDevice() {
  const allocated = [];
  let clock = 15_000n;
  return {
    features: new Set(['timestamp-query']), allocated,
    queue: { submit(list) { for (const commands of list) for (const execute of commands.run) execute(); }, async onSubmittedWorkDone() {} },
    createQuerySet({ count }) {
      const set = { values: new BigUint64Array(count), destroy() { this.destroyed = true; } };
      allocated.push(set);
      return set;
    },
    createBuffer({ size }) {
      return { data: new ArrayBuffer(size), async mapAsync() {}, getMappedRange() { return this.data; }, unmap() {}, destroy() {} };
    },
    createCommandEncoder() {
      const run = [];
      return {
        beginComputePass({ timestampWrites: writes } = {}) {
          let dispatches = 0;
          return {
            setBindGroup() {}, setPipeline() {}, dispatchWorkgroups() { dispatches++; }, dispatchWorkgroupsIndirect() { dispatches++; },
            end() {
              run.push(() => {
                if (writes) writes.querySet.values[writes.beginningOfPassWriteIndex] = clock;
                clock += BigInt(dispatches) * 1500n;
                if (writes) writes.querySet.values[writes.endOfPassWriteIndex] = clock;
              });
            },
          };
        },
        resolveQuerySet(set, start, count, dst, offset) {
          run.push(() => new BigUint64Array(dst.data, offset, count).set(set.values.subarray(start, start + count)));
        },
        copyBufferToBuffer(src, off, dst, at, size) { run.push(() => new Uint8Array(dst.data, at, size).set(new Uint8Array(src.data, off, size))); },
        finish() { return { run }; },
      };
    },
  };
}

const device = makeDevice();
const pipeline = { label: 'fixture_pipeline' };
const inspectPipeline = () => ({ variant: 'fixture', constants: { WIDTH: 16 } });
let geometry = 2, omitSubmit = false, rawCount = 1, rawTimestampOwner = false, dropRaw = false;
const priorWrites = { querySet: { values: new BigUint64Array(2) }, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
const generator = {
  _state: { currentSeqLen: 0 },
  async _prefill(ids) {
    const recorder = new CommandRecorder(device);
    for (let i = 0; i < 2700; i++) recorder.recordDispatch(pipeline, {}, [geometry, 1, 1], 'dense');
    recorder.recordDispatchIndirect(pipeline, {}, {}, 4, 'indirect');
    if (!omitSubmit) recorder.submit();
    const raw = device.createCommandEncoder();
    const pass = raw.beginComputePass(rawTimestampOwner ? { timestampWrites: priorWrites } : {});
    pass.setPipeline(pipeline);
    for (let i = 0; i < rawCount; i++) pass.dispatchWorkgroups(3);
    pass.end();
    // A native pass can contain several different direct and indirect dispatches.
    const multiple = raw.beginComputePass();
    multiple.setPipeline(pipeline);
    multiple.dispatchWorkgroups(6);
    multiple.dispatchWorkgroupsIndirect({}, 12);
    multiple.end();
    const preowned = raw.beginComputePass({ timestampWrites: priorWrites });
    preowned.setPipeline(pipeline);
    preowned.dispatchWorkgroups(5);
    preowned.end();
    if (!dropRaw) device.queue.submit([raw.finish(), unknownCommand]);
    const abandoned = new CommandRecorder(device);
    abandoned.recordDispatch(pipeline, {}, [1, 1, 1], 'abandoned');
    this._state.currentSeqLen += ids.length;
    return new Float32Array([0, 1]);
  },
  async _decodeStepToLogits() { throw new Error('decode fixture injection'); },
};
const unknownCommand = device.createCommandEncoder().finish();
const originals = [device.createCommandEncoder, device.queue.submit, CommandRecorder.prototype.recordDispatch, generator._prefill];
function request(selected = []) {
  generator._state.currentSeqLen = 0;
  return traceKernelRequest({ device, generator, selected, observeScope: () => true, inspectPipeline }, () => generator._prefill([1, 2], { profile: false }));
}
const baseline = await request();
const [scope] = Object.keys(baseline.scopeRows);
const summary = dispatchSummary(baseline.scopeRows[scope]);
assert.equal(summary.submitted, 2705);
assert.equal(summary.eligibleRaw, 1);
assert.equal(summary.recorded, 2701);
assert.equal(summary.inventory.length, 4);
assert.equal(summary.inventory.some(row => row.label === 'abandoned'), false);
assert.equal(baseline.unknownSubmissions[scope], 1);
const selected = selectDispatches(baseline.scopeRows, 4, 0);
assert.equal(selected.length, 2);
assert.equal(selected[1].row.kind, 'indirect');
assert.equal(selected[1].row.indirectOffset, 4);
const allSelected = selectDispatches(baseline.scopeRows, 16, 0);
const native = allSelected.filter(s => s.row.recordedId === null);
assert.equal(allSelected.length, 3);
assert.equal(native.length, 1);
assert.deepEqual(native[0].row.rawPass, { id: 0, dispatches: 1, timestampOwner: false });
assert.deepEqual(baseline.scopeRows[scope].filter(r => r.recordedId === null).map(r => r.rawPass.dispatches), [1, 2, 2, 1]);
const combined = await request(allSelected);
assert.deepEqual(combined.timings, [0.0015, 0.0015, 0.0015]);
assert.deepEqual(dispatchSummary(combined.scopeRows[scope]), summary);
assert.equal(summary.orderedSha256, createHash('sha256').update(JSON.stringify(baseline.scopeRows[scope].map(({ rawPass, ...row }) => row))).digest('hex'));
for (const row of baseline.scopeRows[scope].filter(r => r.rawPass?.dispatches === 2 || r.rawPass?.timestampOwner)) {
  await assert.rejects(() => request([{ scope, row }]), /requires an observed single-dispatch/);
}
rawCount = 2;
await assert.rejects(() => request(native), /did not contain one dispatch/);
rawCount = 1;
rawTimestampOwner = true;
await assert.rejects(() => request(native), /collided with another timestamp/);
rawTimestampOwner = false;
dropRaw = true;
await assert.rejects(() => request(native), /never submitted/);
dropRaw = false;
const sampled = await request(selected);
assert.deepEqual(dispatchSummary(sampled.scopeRows[scope]), summary);
assert.deepEqual(sampled.calls, baseline.calls);
assert.deepEqual(sampled.timings, [0.0015, 0.0015]);
assert.equal(device.allocated.at(-1).values.length, 4);
assert(device.allocated.at(-1).destroyed);
assert.throws(() => selectDispatches(baseline.scopeRows, 1, 0), /insufficient/);
assert.notEqual(selectDispatches(baseline.scopeRows, 4, 1)[0].row.recordedId, selected[0].row.recordedId);
geometry = 4;
await assert.rejects(() => request(selected), /identity changed/);
geometry = 2;
omitSubmit = true;
await assert.rejects(() => request(selected), /never submitted/);
assert(device.allocated.every(set => set.destroyed));
assert.deepEqual([device.createCommandEncoder, device.queue.submit, CommandRecorder.prototype.recordDispatch, generator._prefill], originals);

const records = [];
await assert.rejects(() => runInklingKernelProfile({ device: { features: new Set() }, prefillChunk: 64, runIndex: 0,
  record: row => records.push(row) }), /lacks timestamp-query/);
assert.equal(records[0].type, 'kernel-profile-unavailable');
await assert.rejects(() => runInklingKernelProfile({ device, prefillChunk: 128, runIndex: 0 }));
const positions = [];
for (let start = 0; start < 1000; start += 64) positions.push({ phase: 'prefill', startPos: start, rows: Math.min(64, 1000 - start), step: null });
for (let step = 1; step <= 31; step++) positions.push({ phase: 'decode', startPos: 999 + step, rows: 1, step });
for (const c of positions) {
  if (c.startPos === 960 || [2, 16, 31].includes(c.step)) Object.assign(c, { logitsSha256: 'f'.repeat(64), logitValues: 100029 });
}
checkKernelCalls(positions, 1000, 100029);
assert.throws(() => checkKernelCalls(positions, 1000, 100512), /full-vocabulary/);
positions[1].rows--;
assert.throws(() => checkKernelCalls(positions, 1000, 100029), /Changed prefill chunks/);
// Drive the complete control + bounded probe for both frozen request shapes. Use real
// retained output IDs and hashes. This CPU fixture supplies input digests at the tokenizer boundary.
const referencePath = new URL('../../reports/inkling-verification-20261206/verify-timing-0-64.jsonl', import.meta.url);
const reference = readFileSync(referencePath, 'utf8').trim().split('\n').map(JSON.parse)
  .filter(r => r.type === 'decode-request' && r.width === 0 && r.phase === 'measured');
assert.equal(reference.length, 2);
const ordinary = makeDevice();
const byInputs = new Map(reference.map(r => [Array.from({ length: r.promptTokens }, (_, i) => i), r]));
let tweakLogits = false, executions = 0;
function issueDispatch(raw = false) {
  if (raw) {
    const enc = ordinary.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline); pass.dispatchWorkgroups(2); pass.end();
    ordinary.queue.submit([enc.finish()]);
    return;
  }
  const r = new CommandRecorder(ordinary);
  r.recordDispatch(pipeline, {}, [1, 1, 1], 'one');
  r.submit();
}
const model = {
  generator: {
    _state: { currentSeqLen: 0 },
    async _prefill(ids, opts) {
      issueDispatch(ids.length > 13);
      this._state.currentSeqLen += ids.length;
      return opts._returnHidden ? {} : new Float32Array([0, 1]);
    },
    async _decodeStepToLogits() {
      issueDispatch();
      this._state.currentSeqLen++;
      return { logits: new Float32Array([0, tweakLogits && executions % 2 === 0 ? 2 : 1]) };
    },
  },
  modelConfig: { vocabSize: 2 },
  reset() { this.generator._state.currentSeqLen = 0; },
  async generateTokenIds(_, opts) {
    executions++;
    const { inputIds: ids } = opts;
    assert.equal(opts.profile, false);
    assert.equal(opts.speculation, null);
    for (let start = 0; start < ids.length; start += 64) {
      await this.generator._prefill(ids.slice(start, start + 64), { ...opts, _returnHidden: start + 64 < ids.length });
    }
    for (let i = 1; i < opts.maxTokens; i++) await this.generator._decodeStepToLogits([i], opts);
    return { inputTokenIds: ids, tokenIds: byInputs.get(ids).tokenIds, stats: { loopRollbackMode: 'delta' } };
  },
};
const ctx = { pipeline: model, device: ordinary, prefillChunk: 64, runIndex: 0,
  shortIds: [...byInputs.keys()].find(ids => ids.length < 64), longIds: [...byInputs.keys()].find(ids => ids.length === 1000),
  hashJson: values => byInputs.get(values)?.inputSha256 ?? createHash('sha256').update(JSON.stringify(values)).digest('hex'),
  greedy: {}, setMode(mode) { assert.equal(mode, 'delta'); }, checkHost() {}, watch() { return 0n; }, record(row) { records.push(row); } };
await runInklingKernelProfile(ctx);
const sampleReports = records.filter(row => row.type === 'kernel-profile-samples');
assert.deepEqual(sampleReports.map(row => row.workload), ['short', '1000']);
assert.deepEqual(sampleReports.map(row => row.samples.length), [4, 5]);
for (const row of sampleReports) {
  assert.equal(row.querySlots, row.samples.length * 2);
  assert(row.samples.every(s => s.gpuMs === 0.0015 && s.submittedIndex === 0));
  assert(Object.values(row.coverage).every(c => c.sampled === 1 && c.observedUnsampled === 0));
}
const longPrefill = Object.entries(sampleReports[1].coverage).filter(([name]) => name.startsWith('prefill/'));
assert.deepEqual(longPrefill.map(([name]) => name), ['prefill/0/64', 'prefill/960/40']);
assert(longPrefill.every(([, c]) => c.eligibleRecorded === 0 && c.observedRaw === 1 && c.eligibleRaw === 1 && c.sampledRaw === 1));
tweakLogits = true;
await assert.rejects(() => runInklingKernelProfile(ctx), /logits mismatch/);
console.log('inkling-kernel-profile.test: ok');
