import assert from 'node:assert/strict';

// Whole-token program contract on a fake device: the token input and the valid
// positions come from operation declarations, not from which observed words differ.

globalThis.GPUBufferUsage ??= {
  MAP_READ: 0x1, MAP_WRITE: 0x2, COPY_SRC: 0x4, COPY_DST: 0x8, INDEX: 0x10,
  VERTEX: 0x20, UNIFORM: 0x40, STORAGE: 0x80, INDIRECT: 0x100, QUERY_RESOLVE: 0x200,
};
globalThis.GPUMapMode ??= { READ: 0x1, WRITE: 0x2 };

const { WholeTokenProgram } = await import("../../src/inference/pipelines/text/generator/whole-token/whole-token-program.js");
const { declareStepContract } = await import('../../src/gpu/step-contract.js');
const { PreparedDecodeWorkspace } = await import('../../src/gpu/prepared-decode-workspace.js');

const U = GPUBufferUsage;

function makeBuffer(label, size, usage) {
  const bytes = new Uint8Array(size);
  return {
    label, size, usage, bytes,
    async mapAsync() {},
    getMappedRange(offset = 0, length = size - offset) { return bytes.slice(offset, offset + length).buffer; },
    unmap() {},
    destroy() {},
  };
}

function makeDevice() {
  const device = {
    dropNextSubmit: false,
    limits: { minUniformBufferOffsetAlignment: 256, maxBufferSize: 1 << 24 },
    createBuffer: ({ label, size, usage }) => makeBuffer(label, size, usage),
    createBindGroup: (desc) => ({ label: desc.label, entries: desc.entries }),
    createCommandEncoder() {
      const ops = [];
      let pipeline = null;
      const groups = [];
      return {
        copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
          ops.push(() => dst.bytes.set(src.bytes.subarray(srcOffset, srcOffset + size), dstOffset));
        },
        clearBuffer(buffer, offset = 0, size = buffer.size - offset) { ops.push(() => buffer.bytes.fill(0, offset, offset + size)); },
        beginComputePass: () => ({
          setPipeline(p) { pipeline = p; },
          setBindGroup(index, group) { groups[index] = group; },
          dispatchWorkgroups() { const p = pipeline; const g = [...groups]; ops.push(() => p.run(g[0])); },
          end() {},
        }),
        finish: () => ({ ops }),
      };
    },
    queue: {
      async onSubmittedWorkDone() {},
      writeBuffer(buffer, offset, data, dataOffset = 0, size) {
        const elem = ArrayBuffer.isView(data) ? (data.BYTES_PER_ELEMENT ?? 1) : 1;
        const base = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
        const start = dataOffset * elem;
        const length = size === undefined ? base.byteLength - start : size * elem;
        buffer.bytes.set(base.subarray(start, start + length), offset);
      },
      submit(commandBuffers) {
        if (device.dropNextSubmit) { device.dropNextSubmit = false; return; }
        for (const commandBuffer of commandBuffers) for (const op of commandBuffer.ops) op();
      },
    },
  };
  return device;
}

function makeRecorder(device) {
  let encoder = null;
  const raw = () => (encoder ??= device.createCommandEncoder());
  return {
    device,
    getEncoder: () => raw(),
    beginComputePass: () => raw().beginComputePass(),
    recordDispatch(pipeline, bindGroup, workgroups) {
      const pass = raw().beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(...workgroups);
      pass.end();
    },
    recordDispatchIndirect() { throw new Error('unused'); },
    createTempBuffer: (size, usage, label) => device.createBuffer({ size, usage, label }),
    trackTemporaryBuffer() {},
    submitPartial() {},
    submit() { device.queue.submit([raw().finish()]); encoder = null; },
  };
}

const word = (buffer, offset = 0) => new DataView(buffer.bytes.buffer).getUint32(offset, true);

// One fake decode step: out = token + 1000 * pos, appended to a KV row and read back.
function makeModel(device, { kvRows = 64 } = {}) {
  const res = {
    tokens: device.createBuffer({ label: 'tokens', size: 4, usage: U.STORAGE | U.COPY_DST }),
    uniform: device.createBuffer({ label: 'step_uniform', size: 16, usage: U.UNIFORM | U.COPY_DST }),
    out: device.createBuffer({ label: 'out', size: 4, usage: U.STORAGE | U.COPY_SRC }),
    kv: device.createBuffer({ label: 'kv', size: kvRows * 4, usage: U.STORAGE | U.COPY_DST }),
    staging: device.createBuffer({ label: 'staging', size: 4, usage: U.MAP_READ | U.COPY_DST }),
    layout: { label: 'layout' },
    pipeline: {
      run(group) {
        const entry = (binding) => group.entries.find((e) => e.binding === binding).resource;
        const u = entry(0);
        const t = entry(1);
        const pos = word(u.buffer, u.offset ?? 0);
        const token = word(t.buffer, t.offset ?? 0);
        new DataView(entry(2).buffer.bytes.buffer).setUint32(0, token + 1000 * pos, true);
      },
    },
  };
  return res;
}

function recordStep(device, recorder, res, pos, token, options) {
  const {
    declareToken = true, kvMax = Infinity, regime = null, uniformBytes = 16, writeToken = true, stepBase = null,
    dryStop = null, gpuUniform = null,
  } = options;
  if (declareToken) declareStepContract(recorder, { kind: 'token-input', buffer: res.tokens, offset: 0, count: 1 });
  if (writeToken) device.queue.writeBuffer(res.tokens, 0, new Uint32Array([token]));
  declareStepContract(recorder, { kind: 'position-range', owner: 'kv-cache', min: 0, max: kvMax });
  if (regime) declareStepContract(recorder, { kind: 'position-range', owner: 'regime', ...regime(pos) });
  // Word 1 counts decode steps from stepBase when given: affine in the position inside
  // one generation, but on a different line in a generation that starts elsewhere.
  device.queue.writeBuffer(res.uniform, 0, new Uint32Array([pos, stepBase === null ? 0 : pos - stepBase, 0, 0])
    .subarray(0, uniformBytes / 4));
  const group = device.createBindGroup({
    label: 'step', layout: res.layout, entries: [
      { binding: 0, resource: { buffer: res.uniform } },
      { binding: 1, resource: { buffer: res.tokens } },
      { binding: 2, resource: { buffer: res.out } },
    ],
  });
  if (gpuUniform === 'copy') recorder.getEncoder().copyBufferToBuffer(res.tokens, 0, res.uniform, 0, 4);
  if (gpuUniform === 'clear') recorder.getEncoder().clearBuffer(res.uniform, 0, 4);
  recorder.recordDispatch(res.pipeline, group, [1]);
  recorder.getEncoder().copyBufferToBuffer(res.out, 0, res.kv, pos * 4, 4);
  recorder.getEncoder().copyBufferToBuffer(res.out, 0, res.staging, 0, 4);
  if (dryStop) throw dryStop;
  recorder.submit();
}

async function observeStep(program, device, res, pos, token, options = {}, method = 'observe') {
  const identity = options.identity ?? ['plan-a'];
  return program[method](pos, token, async (attach) => {
    const recorder = makeRecorder(device);
    attach(recorder);
    recordStep(device, recorder, res, pos, token, options);
    return word(res.staging);
  }, () => identity);
}

// A verified multi-token prefill can skip positions between recorded decode
// observations. Only a consecutive suffix may become a new affine token program.
{
  const device = makeDevice();
  const res = makeModel(device);
  const program = new WholeTokenProgram(device);
  for (const pos of [10, 12, 13, 14]) assert.equal(await observeStep(program, device, res, pos, 42), 42 + 1000 * pos);
  assert.equal(program.ready, false, 'A position jump starts a fresh capture window');
  assert.equal(program.stats.restarts, 1);
  await observeStep(program, device, res, 15, 42);
  assert.equal(program.ready, true);
  assert.equal(program.rejects(16, ['plan-a']), null);
  assert.equal((await program.run(16, 99))[0], 16099);
  assert.equal(word(res.kv, 16 * 4), 16099);
  program.destroy();
}

// The traced failure: four identical input tokens make the token write constant.
// The declared token input still feeds each replayed token.
{
  const device = makeDevice();
  const res = makeModel(device);
  const program = new WholeTokenProgram(device);
  for (const pos of [10, 11, 12, 13]) assert.equal(await observeStep(program, device, res, pos, 42), 42 + 1000 * pos);
  assert.equal(program.ready, true);
  assert.equal(program.rejects(14, ['plan-a']), null);
  assert.equal((await program.run(14, 99))[0], 99 + 14000);
  assert.equal((await program.run(15, 5))[0], 5 + 15000);
  assert.equal(word(res.kv, 15 * 4), 5 + 15000);
  program.destroy();
}

// A session keeps its bind groups across answers. After an answer too short to build a program, the next
// program meets groups it never saw created. Each list names the scratch buffer of every step: two warm-up
// steps, then four observed ones. A slot keeps one group, so it is reused only while its buffer stays.
for (const [store, buffers, createdBefore] of [
  ['structure', [0, 1, 0, 1, 0, 1], [2, 2, 2, 2]],
  ['slot', [0, 0, 0, 0, 0, 0], [1, 1, 1, 1]],
  ['slot', [0, 1, 1, 0, 1, 0], [2, 2, 3, 4]],
]) {
  const device = makeDevice(), res = makeModel(device), workspace = new PreparedDecodeWorkspace(device);
  const scratch = ['a', 'b'].map((label) => device.createBuffer({ label, size: 4, usage: U.STORAGE | U.COPY_SRC }));
  let created = 0, turn = 0;
  const createBindGroup = device.createBindGroup;
  device.createBindGroup = (desc) => { created++; return createBindGroup(desc); };
  const step = (pos, token, attach = () => {}) => {
    const recorder = makeRecorder(device);
    recorder.createTempBuffer = () => scratch[buffers[turn++]];
    attach(recorder);
    declareStepContract(recorder, { kind: 'token-input', buffer: res.tokens, offset: 0, count: 1 });
    device.queue.writeBuffer(res.tokens, 0, new Uint32Array([token]));
    device.queue.writeBuffer(res.uniform, 0, new Uint32Array([pos, 0, 0, 0]));
    const out = recorder.createTempBuffer();
    const descriptor = { label: 'step', layout: res.layout, entries: [
      { binding: 0, resource: { buffer: res.uniform } }, { binding: 1, resource: { buffer: res.tokens } }, { binding: 2, resource: { buffer: out } },
    ] };
    recorder.recordDispatch(res.pipeline, store === 'slot' ? workspace.getBindGroup('step', descriptor) : workspace.getCachedBindGroup(descriptor), [1]);
    recorder.getEncoder().copyBufferToBuffer(out, 0, res.staging, 0, 4);
    recorder.submit();
    return word(res.staging);
  };
  for (const pos of [8, 9]) assert.equal(step(pos, 42), 42 + 1000 * pos);
  const program = new WholeTokenProgram(device);
  for (const pos of [10, 11, 12, 13]) {
    assert.equal(created, createdBefore[pos - 10], `${store}: a kept group is reused while its buffers stay`);
    assert.equal(await program.observe(pos, 42, async (attach) => step(pos, 42, attach), () => ['plan-a']), 42 + 1000 * pos);
  }
  assert.equal(program.ready, true);
  assert.equal((await program.run(14, 99))[0], 14099);
  program.destroy();
}

// A kept slot group that reads a scratch buffer an earlier command wrote must follow the program's own copy
// of that scratch buffer. Replayed as it was, it would read what the last observed step left there.
{
  const device = makeDevice(), res = makeModel(device), workspace = new PreparedDecodeWorkspace(device);
  const scratch = device.createBuffer({ label: 'scratch', size: 4, usage: U.STORAGE | U.COPY_SRC });
  const step = (pos, token, attach = () => {}) => {
    const recorder = makeRecorder(device);
    recorder.createTempBuffer = () => scratch;
    attach(recorder);
    declareStepContract(recorder, { kind: 'token-input', buffer: res.tokens, offset: 0, count: 1 });
    device.queue.writeBuffer(res.tokens, 0, new Uint32Array([token]));
    device.queue.writeBuffer(res.uniform, 0, new Uint32Array([pos, 0, 0, 0]));
    const temp = recorder.createTempBuffer();
    const bind = (input, output) => ({ label: 'step', layout: res.layout, entries: [
      { binding: 0, resource: { buffer: res.uniform } }, { binding: 1, resource: { buffer: input } }, { binding: 2, resource: { buffer: output } },
    ] });
    recorder.recordDispatch(res.pipeline, workspace.getCachedBindGroup(bind(res.tokens, temp)), [1]);
    recorder.recordDispatch(res.pipeline, workspace.getBindGroup('second', bind(temp, res.out)), [1]);
    recorder.getEncoder().copyBufferToBuffer(res.out, 0, res.staging, 0, 4);
    recorder.submit();
    return word(res.staging);
  };
  for (const pos of [8, 9]) assert.equal(step(pos, 42), 42 + 2000 * pos);
  const program = new WholeTokenProgram(device);
  for (const pos of [10, 11, 12, 13]) await program.observe(pos, 42, async (attach) => step(pos, 42, attach), () => ['plan-a']);
  assert.equal(program.ready, true);
  assert.equal((await program.run(14, 99))[0], 99 + 2000 * 14, 'the second command reads this token, not the last observed one');
  program.destroy();
}

// A caller may reuse its identity collection. Mutating it must not rewrite the
// saved observation and admit commands compiled for the previous plan.
{
  const device=makeDevice(),res=makeModel(device),program=new WholeTokenProgram(device),identity=['plan-before'];
  for(const pos of [10,11,12,13])await observeStep(program,device,res,pos,42,{identity});
  identity[0]='plan-after';
  assert.match(program.rejects(14,identity),/execution plan or a bound resource changed/);
  program.destroy();
}

// GPU-selected recovery counts must stay in the allocation the GPU writes, rather
// than a separately packed copy of its CPU initialization. Exercise both lifetimes.
for (const transient of [false, true]) for (const gpuUniform of ['copy', 'clear']) {
  const device = makeDevice(), res = makeModel(device), program = new WholeTokenProgram(device);
  res.pipeline.run = group => {
    const uniform = group.entries.find(entry => entry.binding === 0).resource;
    const input = group.entries.find(entry => entry.binding === 1).resource;
    const output = group.entries.find(entry => entry.binding === 2).resource;
    const base = uniform.offset ?? 0;
    new DataView(output.buffer.bytes.buffer).setUint32(0,
      word(input.buffer) + 1000 * word(uniform.buffer, base) + 10 * word(uniform.buffer, base + 4), true);
  };
  const run = async (pos, token) => program.observe(pos, token, async attach => {
    const recorder = makeRecorder(device); attach(recorder);
    if (transient) res.uniform = recorder.createTempBuffer(16, U.UNIFORM | U.COPY_DST, 'recovery_params');
    recordStep(device, recorder, res, pos, token, { gpuUniform, stepBase: 0 });
    return word(res.staging);
  }, () => ['gpu-written-uniform']);
  for (const pos of [10, 11, 12, 13]) assert.equal(await run(pos, 42), (gpuUniform === 'copy' ? 42042 : 42) + 10 * pos);
  assert.equal(program.ready, true);
  assert.equal((await program.run(14, 99))[0], (gpuUniform === 'copy' ? 99099 : 99) + 140);
  assert.equal((await program.run(15, 5))[0], (gpuUniform === 'copy' ? 5005 : 5) + 150);
  program.destroy();
}

// Without a declared token input, identical tokens cannot be told from a constant: fail closed.
{
  const device = makeDevice();
  const res = makeModel(device);
  const program = new WholeTokenProgram(device);
  for (const pos of [10, 11, 12]) await observeStep(program, device, res, pos, 42, { declareToken: false });
  await assert.rejects(observeStep(program, device, res, 13, 42, { declareToken: false }), /No operation declared the decode step's input token/);
  program.destroy();
}

// An undeclared word that tracks the token is rejected rather than inferred.
{
  const device = makeDevice();
  const res = makeModel(device);
  const program = new WholeTokenProgram(device);
  const tokens = [7, 1234, 99, 5];
  for (let i = 0; i < 3; i++) await observeStep(program, device, res, 10 + i, tokens[i], { declareToken: false });
  await assert.rejects(observeStep(program, device, res, 13, tokens[3], { declareToken: false }), /tracks the input token/);
  program.destroy();
}

// A declared token input that is never written fails the step.
{
  const device = makeDevice();
  const res = makeModel(device);
  const program = new WholeTokenProgram(device);
  await assert.rejects(observeStep(program, device, res, 10, 42, { writeToken: false }), /declared .* but never written/);
  program.destroy();
}

// Declared ranges and copy bounds limit the replay positions; a rejected step
// invalidates the program and the next steps are observed again.
{
  const device = makeDevice();
  const res = makeModel(device);
  const program = new WholeTokenProgram(device);
  for (const pos of [10, 11, 12, 13]) await observeStep(program, device, res, pos, 42, { kvMax: 15 });
  assert.deepEqual(program.positionRange, { owner: 'kv-cache', min: 0, max: 15 });
  assert.equal(program.rejects(14, ['plan-a']), null);
  assert.match(program.rejects(14, ['plan-b']), /execution plan or a bound resource changed/);
  assert.match(program.rejects(15, ['plan-a']), /not the next position 14/);
  await program.run(14, 1);
  await program.run(15, 2);
  assert.match(program.rejects(16, ['plan-a']), /outside \[0, 15\] \(bounded by kv-cache\)/);
  program.invalidate('test');
  assert.equal(program.ready, false);
  assert.equal(program.stats.invalidations, 1);
  for (const pos of [16, 17, 18, 19]) await observeStep(program, device, res, pos, 3, { kvMax: 40 });
  assert.equal(program.ready, true);
  assert.equal((await program.run(20, 8))[0], 8 + 20000);
  program.destroy();
}
{
  const device = makeDevice();
  const res = makeModel(device, { kvRows: 32 });
  const program = new WholeTokenProgram(device);
  for (const pos of [10, 11, 12, 13]) await observeStep(program, device, res, pos, 42);
  assert.deepEqual(program.positionRange, { owner: 'copy to "kv"', min: 0, max: 31 });
  program.destroy();
}

// A declared threshold inside the observation window restarts observation after it;
// so does a change of the bound resources.
{
  const device = makeDevice();
  const res = makeModel(device);
  const program = new WholeTokenProgram(device);
  const regime = (pos) => (pos <= 11 ? { min: 0, max: 11 } : { min: 12, max: Infinity });
  for (const pos of [10, 11, 12, 13, 14]) await observeStep(program, device, res, pos, 42, { regime });
  assert.equal(program.ready, false);
  await observeStep(program, device, res, 15, 42, { regime });
  assert.equal(program.ready, true);
  assert.equal(program.stats.restarts, 1);
  assert.equal(program.positionRange.min, 12);
  program.destroy();
}
{
  const device = makeDevice();
  const res = makeModel(device);
  const program = new WholeTokenProgram(device);
  await observeStep(program, device, res, 10, 42, { identity: ['plan-a'] });
  await observeStep(program, device, res, 11, 42, { identity: ['plan-a'] });
  for (const pos of [12, 13, 14]) await observeStep(program, device, res, pos, 42, { identity: ['plan-b'] });
  assert.equal(program.ready, false);
  await observeStep(program, device, res, 15, 42, { identity: ['plan-b'] });
  assert.equal(program.ready, true);
  assert.equal(program.rejects(16, ['plan-a']), 'the execution plan or a bound resource changed');
  program.destroy();
}

// A binding that reads uniform bytes the step never wrote cannot be replayed.
{
  const device = makeDevice();
  const res = makeModel(device);
  const program = new WholeTokenProgram(device);
  await assert.rejects(observeStep(program, device, res, 10, 42, { uniformBytes: 4 }), /reads bytes the step did not write/);
  program.destroy();
}

// A replay whose command buffer never ran is an error, not the previous token.
{
  const device = makeDevice();
  const res = makeModel(device);
  const program = new WholeTokenProgram(device);
  for (const pos of [10, 11, 12, 13]) await observeStep(program, device, res, pos, 42);
  device.dropNextSubmit = true;
  await assert.rejects(program.run(14, 99), /wrote no sampled token/);
  program.destroy();
}

// A kept program replays a later generation after its first observed step matches it,
// at a position far from the steps it was built from.
{
  const device = makeDevice();
  const res = makeModel(device);
  const program = new WholeTokenProgram(device);
  for (const pos of [10, 11, 12, 13]) await observeStep(program, device, res, pos, 42);
  await program.run(14, 1);
  program.beginGeneration();
  assert.equal(program.awaitingVerification, true);
  assert.equal(await observeStep(program, device, res, 40, 7, {}, 'verify'), 7 + 40000);
  assert.equal(program.ready, true);
  assert.equal(program.awaitingVerification, false);
  assert.deepEqual([program.stats.reused, program.stats.observedSteps, program.stats.invalidations], [true, 0, 0]);
  assert.equal(program.rejects(41, ['plan-a']), null);
  assert.equal((await program.run(41, 9))[0], 9 + 41000);
  assert.equal(word(res.kv, 41 * 4), 9 + 41000);
  // An earlier position than the build steps is checked the same way.
  program.beginGeneration();
  assert.equal(await observeStep(program, device, res, 3, 5, {}, 'verify'), 5 + 3000);
  assert.equal((await program.run(4, 6))[0], 6 + 4000);
  program.destroy();
}

// A word that counts decode steps is affine inside a generation; a generation that starts
// at another offset puts it off the line, so the kept program is dropped and the steps
// are observed again. A changed resource is refused the same way.
{
  const device = makeDevice();
  const res = makeModel(device);
  const program = new WholeTokenProgram(device);
  for (const pos of [10, 11, 12, 13]) await observeStep(program, device, res, pos, 42, { stepBase: 9 });
  program.beginGeneration();
  assert.equal(await observeStep(program, device, res, 31, 7, { stepBase: 30 }, 'verify'), 7 + 31000);
  assert.equal(program.ready, false);
  assert.match(program.stats.lastInvalidation, /kept program does not match position 31: .*word 1/);
  assert.equal(program.stats.observedSteps, 1);
  for (const pos of [32, 33, 34]) await observeStep(program, device, res, pos, 7, { stepBase: 30 });
  assert.equal(program.ready, true);
  assert.equal((await program.run(35, 2))[0], 2 + 35000);
  program.beginGeneration();
  await observeStep(program, device, res, 50, 7, { stepBase: 30, identity: ['plan-b'] }, 'verify');
  assert.equal(program.ready, false);
  assert.match(program.stats.lastInvalidation, /execution plan or a bound resource changed/);
  await assert.rejects(observeStep(program, device, res, 51, 7, {}, 'verify'), /No kept program awaits verification/);
  program.destroy();
}

// A kept program verified ahead on a step that is recorded but never submitted replays
// that same position; a mismatch drops it without counting the step as an observation;
// a step that submits instead of stopping is refused.
{
  const device = makeDevice();
  const res = makeModel(device);
  const program = new WholeTokenProgram(device);
  for (const pos of [10, 11, 12, 13]) await observeStep(program, device, res, pos, 42);
  const stop = { stop: true };
  const ahead = (pos, options = {}) => program.verifyAhead(pos, 0, async (attach) => {
    const recorder = makeRecorder(device);
    attach(recorder);
    recordStep(device, recorder, res, pos, 0, { ...options, dryStop: options.submits ? null : stop });
  }, () => ['plan-a'], [], stop);
  program.beginGeneration();
  assert.equal(await ahead(40), true);
  assert.equal(word(res.kv, 40 * 4), 0, 'the verified step never ran');
  assert.deepEqual([program.ready, program.awaitingVerification, program.stats.reused, program.stats.observedSteps],
    [true, false, true, 0]);
  assert.equal(program.rejects(40, ['plan-a']), null, 'replay starts at the verified position');
  assert.equal((await program.run(40, 9))[0], 9 + 40000);
  assert.equal(word(res.kv, 40 * 4), 9 + 40000);
  program.beginGeneration();
  assert.equal(await ahead(60, { stepBase: 50 }), false);
  assert.equal(program.ready, false);
  assert.equal(program.stats.observedSteps, 0, 'a step that never ran is not an observation');
  assert.match(program.stats.lastInvalidation, /does not match position 60 ahead of time: .*word 1/);
  for (const pos of [20, 21, 22, 23]) await observeStep(program, device, res, pos, 42);
  program.beginGeneration();
  await assert.rejects(ahead(30, { submits: true }), /must stop before its submit/);
  program.destroy();
}


// GPU feedback links each step to the preceding sampled token without CPU selection.
{
  const device = makeDevice(), res = makeModel(device), program = new WholeTokenProgram(device);
  for (const pos of [10, 11, 12, 13]) await observeStep(program, device, res, pos, 42, { kvMax: 31 });
  const result = await program.runBatch(14, 7, 4);
  assert.deepEqual(result.map(row => row[0]), [14007, 29007, 45007, 62007]);
  for (let i = 0; i < 4; i++) assert.equal(word(res.kv, (14 + i) * 4), result[i][0]);
  assert.equal((await program.run(18, 3))[0], 18003);
  await assert.rejects(program.runBatch(19, 1, 14), /declared position range/);
  assert.equal((await program.run(19, 5))[0], 19005);
  program.resumeAfterRestore(14);
  device.dropNextSubmit = true;
  await assert.rejects(program.runBatch(14, 7, 2), /Batched token readback failed/);
  program.destroy();
}

// A readback for an early step can be delivered while later readbacks remain pending.
// Settlement retains every GPU resource until all queued steps have completed.
{
  const device = makeDevice(), res = makeModel(device), program = new WholeTokenProgram(device);
  for (const pos of [10,11,12,13]) await observeStep(program, device, res, pos, 42, { kvMax: 31 });
  const create = device.createBuffer, resolve = [], resources = [];
  device.createBuffer = descriptor => {
    const buffer = create(descriptor);
    if (descriptor.label.startsWith('whole_token_batch_')) {
      resources.push(buffer); buffer.destroyCount = 0; buffer.destroy = () => buffer.destroyCount++;
      if (descriptor.label.includes('readback')) buffer.mapAsync = () => new Promise(done => resolve.push(done));
    }
    return buffer;
  };
  const batch = await program.startBatch(14,7,4), stream = batch.rows[Symbol.asyncIterator]();
  assert.equal(resolve.length,4);
  const first = stream.next(); resolve[0]();
  assert.equal((await first).value[0],14007);
  await stream.return();
  let finished = false;
  const done = batch.settle().then(() => { finished = true; });
  await Promise.resolve(); assert.equal(finished,false);
  assert.ok(resources.every(resource => resource.destroyCount === 0));
  for (const release of resolve.slice(1)) release();
  await done; await batch.settle();
  assert.ok(resources.every(resource => resource.destroyCount === 1));
  assert.equal(program.stats.batchReadbacks,4);
  assert.equal(program.stats.replayedTokens,4);
  assert.equal((await program.run(18,3))[0],18003);
  program.destroy();
}

// Explicit GPU windows retain their input on the device and advance by validated
// count feedback. The ordinary CPU-token and sequential-step guards stay intact.
{
  const previousBuffer = globalThis.GPUBuffer;
  globalThis.GPUBuffer = class GPUBuffer {};
  const device = makeDevice(), res = makeModel(device), identity = ['gpu-window'];
  Object.setPrototypeOf(res.tokens, GPUBuffer.prototype);
  res.tokens.usage |= U.COPY_SRC;
  res.out = makeBuffer('window-output', 8, U.STORAGE | U.COPY_SRC);
  res.staging = makeBuffer('window-feedback', 8, U.MAP_READ | U.COPY_DST);
  let invalidCount = false;
  res.pipeline.run = group => {
    const input = group.entries.find(e => e.binding === 1).resource.buffer;
    const uniform = group.entries.find(e => e.binding === 0).resource;
    const output = group.entries.find(e => e.binding === 2).resource.buffer;
    const pos = word(uniform.buffer, uniform.offset ?? 0);
    new Uint32Array(output.bytes.buffer).set([invalidCount ? 0 : pos % 3 + 1, word(input) + pos * 1000]);
  };
  assert.throws(() => new WholeTokenProgram(device, { tokenInput:res.tokens, maxOutputTokens:0 }), /bounded output/);
  const program = new WholeTokenProgram(device, { tokenInput:res.tokens, maxOutputTokens:4 });
  device.queue.writeBuffer(res.tokens,0,new Uint32Array([42]));
  const observe = pos => program.observe(pos,0,async attach => {
    const recorder=makeRecorder(device);attach(recorder);
    declareStepContract(recorder,{kind:'position-range',owner:'window capacity',min:0,max:40});
    device.queue.writeBuffer(res.uniform,0,new Uint32Array([pos,0,0,0]));
    const group=device.createBindGroup({layout:res.layout,entries:[
      {binding:0,resource:{buffer:res.uniform}},{binding:1,resource:{buffer:res.tokens}},{binding:2,resource:{buffer:res.out}},
    ]});
    recorder.recordDispatch(res.pipeline,group,[1]);
    recorder.getEncoder().copyBufferToBuffer(res.out,4,res.tokens,0,4);
    recorder.getEncoder().copyBufferToBuffer(res.out,0,res.kv,pos*4,4);
    recorder.getEncoder().copyBufferToBuffer(res.out,0,res.staging,0,4);
    recorder.getEncoder().copyBufferToBuffer(res.out,4,res.staging,4,4);
    recorder.submit();return word(res.staging);
  },()=>identity);
  try {
    for(const pos of [10,12,13,16])await observe(pos);
    assert.equal(program.ready,true);
    await assert.rejects(program.run(18,1),/must use runWindow/);
    await assert.rejects(program.runBatch(18,1,2),/cannot use sequential/);
    assert.throws(()=>program.acceptObservedWindow(16,0),/bounded output count/);
    program.acceptObservedWindow(16,2);
    assert.throws(()=>program.acceptObservedWindow(16,2),/bounded output count/);
    const saved=makeBuffer('checkpoint',4,U.COPY_SRC|U.COPY_DST);
    let submitted=0;
    const ports={identity,recordPrefix:encoder=>encoder.copyBufferToBuffer(res.tokens,0,saved,0,4),onSubmitted:()=>submitted++};
    const before=word(res.tokens), result=await program.runWindow(18,ports);
    assert.equal(word(saved),before,'Checkpoint precedes all tentative window commands');
    assert.deepEqual(Array.from(result),[1,before+18000]);
    assert.equal(submitted,1);assert.equal(program.rejects(19,identity),null);
    await assert.rejects(program.runWindow(19,{...ports,identity:['changed-plan']}),/ready matching cursor/);
    await assert.rejects(program.runWindow(19,{...ports,onSubmitted(){throw new Error('injected submission observer');}}),/injected submission observer/);
    await assert.rejects(program.runWindow(19,ports),/ready matching cursor/);
    program.resumeAfterRestore(19);
    device.dropNextSubmit=true;
    await assert.rejects(program.runWindow(19,ports),/invalid output count/);
    program.resumeAfterRestore(19);
    invalidCount=true;
    await assert.rejects(program.runWindow(19,ports),/invalid output count/);
    invalidCount=false;program.resumeAfterRestore(19);
    const staging=program.staging[0], oldMap=staging.mapAsync;
    staging.mapAsync=async()=>{throw new Error('injected map failure');};
    await assert.rejects(program.runWindow(19,ports),/injected map failure/);
    staging.mapAsync=oldMap;program.resumeAfterRestore(19);
    let release;
    staging.mapAsync=()=>new Promise(resolve=>{release=resolve;});
    const pending=program.runWindow(19,ports);
    await assert.rejects(program.runWindow(19,ports),/ready matching cursor/);
    assert.throws(()=>program.resumeAfterRestore(19),/Restored cursor/);
    assert.throws(()=>program.destroy(),/Settle the submitted/);
    release();await pending;staging.mapAsync=oldMap;
    assert.equal(program.rejects(21,identity),null);
    await assert.rejects(program.runWindow(41,ports),/ready matching cursor/);
  } finally {program.destroy();globalThis.GPUBuffer=previousBuffer;}
}

console.log('whole-token-program-contract.test: ok');
