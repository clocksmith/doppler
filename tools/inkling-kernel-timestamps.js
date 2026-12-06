// Diagnostic-only observation of submitted compute dispatches. Normal production requests do
// not install these hooks. Recorded operations can be isolated. Raw passes are timed intact.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { CommandRecorder } from '../src/gpu/command-recorder.js';
import { getPipelineProvenance } from '../src/gpu/kernels/pipeline-cache.js';

export function hook(object, name, wrap) {
  const descriptor = Object.getOwnPropertyDescriptor(object, name);
  assert.equal(typeof object[name], 'function', `missing diagnostic hook ${name}`);
  const replacement = wrap(object[name]);
  Object.defineProperty(object, name, { configurable: true, writable: true, value: replacement });
  return () => descriptor ? Object.defineProperty(object, name, descriptor) : delete object[name];
}

const hash = value => createHash('sha256').update(JSON.stringify(value)).digest('hex');

function eligibleRaw(row) {
  return row.recordedId === null && row.rawPass?.dispatches === 1 && !row.rawPass.timestampOwner;
}

export function dispatchSummary(rows) {
  const inventory = new Map();
  for (const row of rows) {
    const key = JSON.stringify([row.label, row.pipelineLabel, row.pipelineId, row.kind, row.recordedId !== null]);
    const group = inventory.get(key) ?? { label: row.label, pipelineLabel: row.pipelineLabel,
      pipelineId: row.pipelineId, kind: row.kind, recorderOwned: row.recordedId !== null, count: 0 };
    group.count++;
    inventory.set(key, group);
  }
  return { submitted: rows.length, recorded: rows.filter(r => r.recordedId !== null).length,
    eligibleRaw: rows.filter(eligibleRaw).length,
    // Keep the dispatch identity comparable with receipts from before raw pass observation.
    orderedSha256: hash(rows.map(({ rawPass, ...dispatch }) => dispatch)),
    rawPassesSha256: hash(rows.filter(row => row.recordedId === null).map(row => [row.submittedIndex, row.rawPass ?? null])),
    inventory: [...inventory.values()].sort((a, b) => b.count - a.count) };
}

// Allocate samples across the observed operation/pipeline groups, rotating the group and
// occurrence on subsequent runs. A raw pass must have ended with exactly one dispatch.
export function selectDispatches(scopes, capacity, runIndex) {
  const selected = [];
  const n = Object.keys(scopes).length;
  assert(n > 0 && Number.isInteger(runIndex) && runIndex >= 0 && runIndex < 3);
  const perScope = Math.min(32, Math.floor(capacity / (2 * n)));
  assert(Number.isInteger(perScope) && perScope >= 1, 'insufficient timestamp slots for the requested diagnostic scopes');
  for (const [scope, rows] of Object.entries(scopes)) {
    const groups = new Map();
    for (const row of rows) {
      if (row.recordedId === null && !eligibleRaw(row)) continue;
      const key = JSON.stringify([row.label, row.pipelineId, row.pipelineLabel, row.kind]);
      const group = groups.get(key) ?? [];
      if (!groups.has(key)) groups.set(key, group);
      group.push(row);
    }
    const groupsByFrequency = [...groups.values()].sort((a, b) => b.length - a.length);
    const count = Math.min(groupsByFrequency.length, perScope);
    for (let i = 0; i < count; i++) {
      const group = groupsByFrequency[(runIndex * count + i) % groupsByFrequency.length];
      const position = Math.min(group.length - 1, Math.floor(group.length * (runIndex + 0.5) / 3));
      selected.push({ scope, row: group[position] });
    }
  }
  return selected;
}

async function resolveTimestamps(device, querySet, count) {
  const bytes = count * 2 * BigUint64Array.BYTES_PER_ELEMENT;
  let queryBuffer, staging, mapped = false;
  try {
    queryBuffer = device.createBuffer({ label: 'inkling_probe_resolve', size: bytes, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    staging = device.createBuffer({ label: 'inkling_probe_read', size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder({ label: 'inkling_probe_read' });
    encoder.resolveQuerySet(querySet, 0, count * 2, queryBuffer, 0);
    encoder.copyBufferToBuffer(queryBuffer, 0, staging, 0, bytes);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    mapped = true;
    const values = new BigUint64Array(staging.getMappedRange(0, bytes));
    return Array.from({ length: count }, (_, i) => {
      const start = values[i * 2], end = values[i * 2 + 1];
      assert(start > 0n && end >= start, 'missing or inverted completed GPU timestamp');
      return Number(end - start) / 1e6;
    });
  } finally {
    if (mapped) staging.unmap();
    staging?.destroy(); queryBuffer?.destroy();
  }
}

export async function traceKernelRequest({ device, generator, selected = [], recorderPrototype = CommandRecorder.prototype,
  observeScope, inspectPipeline = getPipelineProvenance }, run) {
  assert(!selected.length || device.features.has('timestamp-query'), 'GPU timestamps are unavailable');
  const selection = new Map(selected.map(({ scope, row }, i) => {
    if (row.recordedId !== null) return [[scope, 'recorder', row.recordedId].join('/'), i];
    assert(eligibleRaw(row), 'Raw timestamp selection requires an observed single-dispatch pass without a timestamp owner');
    return [[scope, 'raw', row.rawPass.id].join('/'), i];
  }));
  assert.equal(selection.size, selected.length, 'duplicate selected dispatch');
  const scopeRows = {}, unknownSubmissions = {}, calls = [], submittedSamples = new Set(), packetContents = new WeakMap();
  const pipelineIds = new WeakMap(), provenance = {}, restore = [];
  const querySet = selected.length ? device.createQuerySet({ type: 'timestamp', count: selected.length * 2 }) : null;
  let scope = null, marker = null, step = 0;
  // Encoders and passes below are private to this run. Restore their temporary methods as
  // soon as each native object is finished, without retaining an entire model request.
  function observePass(encoder, descriptor, original, owner, packet) {
    // Count native passes opened outside recordDispatch separately. Isolating a recorded
    // sample can add coalesced passes, but cannot change this native-pass numbering.
    const rawPass = marker ? null : { id: owner.nextRawPass++, dispatches: null, timestampOwner: Boolean(descriptor?.timestampWrites) };
    const index = rawPass ? selection.get([owner.name, 'raw', rawPass.id].join('/')) : marker?.sample;
    if (index !== undefined) assert(!descriptor?.timestampWrites, 'the diagnostic collided with another timestamp owner');
    const pass = original.call(encoder, index === undefined ? descriptor : {
      ...descriptor, timestampWrites: { querySet, beginningOfPassWriteIndex: index * 2, endOfPassWriteIndex: index * 2 + 1 },
    });
    const hooks = [];
    let pipeline, dispatches = 0;
    hooks.push(hook(pass, 'setPipeline', fn => function (p) { pipeline = p; return fn.call(this, p); }));
    for (const method of ['dispatchWorkgroups', 'dispatchWorkgroupsIndirect']) {
      hooks.push(hook(pass, method, fn => function (...args) {
        assert(pipeline, 'submitted dispatch has no pipeline');
        if (!pipelineIds.has(pipeline)) {
          const identity = inspectPipeline(pipeline);
          const id = identity ? hash(identity) : null;
          pipelineIds.set(pipeline, id);
          if (id) provenance[id] = identity;
        }
        const direct = method === 'dispatchWorkgroups';
        const row = { recordedId: marker?.id ?? null, label: marker?.label ?? null, pipelineId: pipelineIds.get(pipeline),
          pipelineLabel: pipeline.label || null, kind: direct ? 'direct' : 'indirect',
          workgroups: direct ? [args[0], args[1] ?? 1, args[2] ?? 1] : null, indirectOffset: direct ? null : args[1] ?? 0 };
        if (row.recordedId === null && rawPass) row.rawPass = rawPass;
        const result = fn.apply(this, args);
        packet.push({ row, scope: owner.name, sample: index }); dispatches++;
        return result;
      }));
    }
    hooks.push(hook(pass, 'end', fn => function () {
      try {
        const result = fn.call(this);
        if (rawPass) rawPass.dispatches = dispatches;
        if (index !== undefined) assert.equal(dispatches, 1, 'timestamped pass did not contain one dispatch');
        return result;
      } finally { for (const undo of hooks.reverse()) undo(); }
    }));
    return pass;
  }

  try {
    for (const method of ['_prefill', '_decodeStepToLogits']) {
      restore.push(hook(generator, method, fn => async function (ids, options, ...rest) {
        assert(!options.profile, 'diagnostic requires ordinary command recording');
        const prefill = method === '_prefill';
        const ctx = { phase: prefill ? 'prefill' : 'decode', startPos: this._state.currentSeqLen,
          rows: prefill ? ids.length : 1, step: prefill ? null : ++step };
        ctx.name = [ctx.phase, ctx.startPos, ctx.rows].join('/');
        calls.push(ctx);
        const previous = scope;
        scope = observeScope(ctx) ? { name: ctx.name, nextId: 0, nextRawPass: 0 } : null;
        if (scope) {
          assert(!Object.hasOwn(scopeRows, ctx.name), 'duplicate profile scope');
          scopeRows[ctx.name] = [];
          unknownSubmissions[ctx.name] = 0;
        }
        try {
          const result = await fn.call(this, ids, options, ...rest);
          const logits = prefill ? result : result?.logits;
          if (scope && logits instanceof Float32Array) {
            assert(logits.every(Number.isFinite), 'Nonfinite logits inside diagnostic scope');
            ctx.logitValues = logits.length;
            ctx.logitsSha256 = createHash('sha256').update(logits).digest('hex');
          }
          return result;
        } finally { scope = previous; }
      }));
    }
    restore.push(hook(device, 'createCommandEncoder', fn => function (...args) {
      const encoder = fn.apply(this, args);
      if (!scope) return encoder;
      const owner = scope, packet = [], hooks = [];
      hooks.push(hook(encoder, 'beginComputePass', begin => function (desc) {
        return observePass(this, desc, begin, owner, packet);
      }));
      hooks.push(hook(encoder, 'finish', finish => function (...finishArgs) {
        try {
          const command = finish.apply(this, finishArgs);
          packetContents.set(command, packet);
          return command;
        } finally { for (const undo of hooks.reverse()) undo(); }
      }));
      return encoder;
    }));
    restore.push(hook(device.queue, 'submit', fn => function (commands) {
      const list = [...commands];
      const result = fn.call(this, list);
      if (scope) unknownSubmissions[scope.name] += list.filter(command => !packetContents.has(command)).length;
      for (const command of list) for (const { row, scope: name, sample } of packetContents.get(command) ?? []) {
        row.submittedIndex = scopeRows[name].length;
        scopeRows[name].push(row);
        if (sample !== undefined) {
          assert(!submittedSamples.has(sample), 'duplicate timestamp submission');
          assert.deepEqual(row, selected[sample].row, 'sampled dispatch identity changed');
          submittedSamples.add(sample);
        }
      }
      return result;
    }));
    for (const [method, labelArg] of [['recordDispatch', 3], ['recordDispatchIndirect', 4]]) {
      restore.push(hook(recorderPrototype, method, fn => function (...args) {
        if (!scope || this.device !== device) return fn.apply(this, args);
        const id = scope.nextId++, sample = selection.get([scope.name, 'recorder', id].join('/'));
        const previous = marker;
        // Isolate just this dispatch. The recorder still owns counters, bindings, geometry and submission.
        if (sample !== undefined) this.closeActiveComputePass();
        marker = { id, sample, label: args[labelArg] ?? 'compute' };
        try { return fn.apply(this, args); }
        finally { marker = previous; if (sample !== undefined) this.closeActiveComputePass(); }
      }));
    }
    const output = await run();
    await device.queue.onSubmittedWorkDone();
    assert.equal(submittedSamples.size, selected.length, 'some selected dispatches were never submitted');
    const timings = querySet ? await resolveTimestamps(device, querySet, selected.length) : [];
    return { output, calls, scopeRows, unknownSubmissions, provenance, timings };
  } finally {
    for (const undo of restore.reverse()) undo();
    querySet?.destroy();
  }
}
